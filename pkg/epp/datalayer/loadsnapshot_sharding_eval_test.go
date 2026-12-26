/*
Copyright 2026 The llm-d Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

// Evaluation harness for https://github.com/llm-d/llm-d-router/issues/6146
// comparing local-only load-snapshot-source against single-owner sharded
// replication over CrossReplicaSyncer (p2p-syncer) using isolated external
// ZMQ PUB/SUB helper processes so CPU and allocation measurements carry zero
// cross-process mock noise.
//
// Nomenclature:
//   N = total endpoint count (= E_pods * D_ranks, 1 ZMQ PUB socket per endpoint)
//   R = EPP replica count
//
// Reproducible commands (raise open-file limit first, e.g. `ulimit -n 65535`):
//
//   # 1. Failover & ORCA per-replica sharing correctness with -race
//   go test -v -race -run '^(TestShardedLoadSnapshotFailover|TestORCALoadSnapshotPerReplicaSharing)$' ./pkg/epp/datalayer/
//
//   # 2. Codec microbenchmark: default gob vs GobEncoder/GobDecoder vs raw binary
//   go test -run '^$' -bench '^BenchmarkLoadSnapshotCodecMicro$' -benchmem ./pkg/epp/datalayer/
//
//   # 3. Pure single-EPP local-only linearity (N=100..2000 x 50/100/200ms)
//   GOMAXPROCS=4 go test -v -run '^$' -bench '^BenchmarkLoadSnapshotLocalLinearity$' -benchtime=1x -timeout=10m ./pkg/epp/datalayer/
//
//   # 4. Pure 4-EPP local-only vs sharded CPU/alloc/latency/failover-herd (R=4, N=100, median of 3)
//   GOMAXPROCS=4 go test -v -run '^$' -bench '^BenchmarkLoadSnapshotLocalVsSharded$' -benchtime=1x -count=3 -timeout=15m ./pkg/epp/datalayer/
//
//   # 5. #6110-parity median-of-5 benchmark (GOMAXPROCS=2, R=4, N=100, 50ms)
//   GOMAXPROCS=2 go test -v -run '^$' -bench '^BenchmarkLoadSnapshotShardedParity6110$' -benchtime=1x -count=5 -timeout=20m ./pkg/epp/datalayer/
//
//   # 6. Pure engine-side 8-DP pod ZMQ PUB fan-out cost (R=1..32 x 50/100ms)
//   GOMAXPROCS=4 go test -v -run '^$' -bench '^BenchmarkLoadSnapshotEngineFanout$' -benchtime=1x -timeout=10m ./pkg/epp/datalayer/
//
//   # 7. vLLM ORCA in-band response-header per-replica sharing (OwnershipPerReplica, R=4, N=100, median of 3)
//   GOMAXPROCS=4 go test -v -run '^$' -bench '^BenchmarkLoadSnapshotORCASharing$' -benchtime=1x -count=3 -timeout=10m ./pkg/epp/datalayer/

package datalayer

import (
	"bufio"
	"bytes"
	"context"
	"encoding/binary"
	"encoding/gob"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net"
	"os"
	"os/exec"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"github.com/cespare/xxhash/v2"
	"github.com/go-logr/logr"
	"github.com/go-zeromq/zmq4"
	"github.com/google/uuid"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/vmihailenco/msgpack/v5"
	k8stypes "k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	attrloadsnapshot "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/loadsnapshot"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/p2p"
	sourceloadsnapshot "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/loadsnapshot"
	sourcenotifications "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
)

var evalPromReg = prometheus.NewRegistry()

func evalReadLocalMetrics(pluginName string) (received, conflated float64) {
	families, err := evalPromReg.Gather()
	if err != nil {
		return 0, 0
	}
	for _, mf := range families {
		switch {
		case strings.HasSuffix(mf.GetName(), "_load_snapshot_source_frames_received_total"):
			for _, m := range mf.GetMetric() {
				for _, lp := range m.GetLabel() {
					if lp.GetName() == "plugin_name" && lp.GetValue() == pluginName {
						received += m.GetCounter().GetValue()
					}
				}
			}
		case strings.HasSuffix(mf.GetName(), "_load_snapshot_source_frames_dropped_total"):
			for _, m := range mf.GetMetric() {
				var nameMatch, reasonMatch bool
				for _, lp := range m.GetLabel() {
					if lp.GetName() == "plugin_name" && lp.GetValue() == pluginName {
						nameMatch = true
					}
					if lp.GetName() == "reason" && lp.GetValue() == "conflated" {
						reasonMatch = true
					}
				}
				if nameMatch && reasonMatch {
					conflated += m.GetCounter().GetValue()
				}
			}
		}
	}
	return received, conflated
}

func evalNewLocalSource(tb testing.TB, ctx context.Context, ttl time.Duration) *sourceloadsnapshot.Source {
	tb.Helper()
	handle := fwkplugin.NewEppHandle(ctx, nil, fwkplugin.WithMetricsRecorder(evalPromReg))
	params := fmt.Sprintf(`{"socketPort": 1, "stalenessTTL": %q}`, ttl.String())
	p, err := sourceloadsnapshot.Factory(attrloadsnapshot.LoadSnapshotSourceType, json.NewDecoder(strings.NewReader(params)), handle)
	require.NoError(tb, err)
	return p.(*sourceloadsnapshot.Source)
}

func evalSelfCPUTime() time.Duration {
	var ru syscall.Rusage
	if err := syscall.Getrusage(syscall.RUSAGE_SELF, &ru); err != nil {
		return 0
	}
	return time.Duration(ru.Utime.Sec)*time.Second + time.Duration(ru.Utime.Usec)*time.Microsecond +
		time.Duration(ru.Stime.Sec)*time.Second + time.Duration(ru.Stime.Usec)*time.Microsecond
}

func evalOpenFDs() int {
	entries, err := os.ReadDir("/proc/self/fd")
	if err != nil {
		return -1
	}
	return len(entries)
}

type evalAttrPeeker interface {
	Peek(fwkplugin.DataKey) (fwkdl.Cloneable, bool)
}

// evalPeekSnap reads the LoadSnapshot via Attributes.Peek (zero clone, zero
// heap allocation on the read path).
func evalPeekSnap(ep fwkdl.Endpoint, key fwkplugin.DataKey) (*attrloadsnapshot.LoadSnapshot, bool) {
	attrs := ep.GetAttributes()
	var raw fwkdl.Cloneable
	var ok bool
	if pk, hasPeek := attrs.(evalAttrPeeker); hasPeek {
		raw, ok = pk.Peek(key)
	} else {
		raw, ok = attrs.Get(key)
	}
	if !ok || raw == nil {
		return nil, false
	}
	snap, ok := raw.(*attrloadsnapshot.LoadSnapshot)
	return snap, ok && snap != nil
}

func evalPreEncodedLoadStat(rank int64) []byte {
	payload, err := msgpack.Marshal([]any{
		"LoadStat",
		int64(4),      // num_running_reqs
		int64(2),      // num_waiting_reqs
		int64(4000),   // num_tokens
		int64(16000),  // max_total_num_tokens
		rank,          // attn_dp_rank
		int64(8192),   // num_waiting_uncached_tokens
		int64(12000),  // num_total_tokens
		int64(128),    // max_running_requests
		int64(500000), // total_prefill_uncached_tokens
		int64(900000), // total_prefill_busy_us
		int64(0),      // num_waiting_prefetch_tokens
		int64(0),      // total_prefetch_tokens
		int64(0),      // total_prefetch_busy_us
		int64(100),    // total_prefill_steps
		int64(200),    // total_decode_steps
		int64(300000), // total_decode_busy_us
		int64(0),      // total_prefetch_reqs
	})
	if err != nil {
		panic(err)
	}
	return payload
}

// TestLoadSnapshotEvalHelper runs external ZMQ PUB or SUB processes when
// LOADSNAPSHOT_EVAL_HELPER is set, keeping parent-process CPU/GC measurements
// isolated from the mock peer fleet.
func TestLoadSnapshotEvalHelper(t *testing.T) {
	mode := os.Getenv("LOADSNAPSHOT_EVAL_HELPER")
	if mode == "" {
		return
	}
	switch mode {
	case "pub":
		engines, err := strconv.Atoi(os.Getenv("EVAL_ENGINES"))
		require.NoError(t, err)
		intervalMs, err := strconv.Atoi(os.Getenv("EVAL_INTERVAL_MS"))
		require.NoError(t, err)
		interval := time.Duration(intervalMs) * time.Millisecond

		ports := make([]int, engines)
		lns := make([]net.Listener, engines)
		for i := range engines {
			ln, err := net.Listen("tcp", "127.0.0.1:0")
			require.NoError(t, err)
			lns[i] = ln
			ports[i] = ln.Addr().(*net.TCPAddr).Port
		}
		for _, ln := range lns {
			_ = ln.Close()
		}

		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		topicBytes := []byte("load")
		for i, port := range ports {
			pub := zmq4.NewPub(ctx)
			require.NoError(t, pub.Listen(fmt.Sprintf("tcp://127.0.0.1:%d", port)))
			body := evalPreEncodedLoadStat(int64(i))
			go func(idx int, sock zmq4.Socket, payload []byte) {
				defer func() { _ = sock.Close() }()
				if intervalMs > 1 {
					time.Sleep(time.Duration(idx%intervalMs) * time.Millisecond)
				}
				ticker := time.NewTicker(interval)
				defer ticker.Stop()
				var seq uint64
				var seqBuf [8]byte
				for {
					select {
					case <-ctx.Done():
						return
					case <-ticker.C:
						seq++
						binary.BigEndian.PutUint64(seqBuf[:], seq)
						_ = sock.Send(zmq4.NewMsgFrom(topicBytes, seqBuf[:], payload))
					}
				}
			}(i, pub, body)
		}

		portStrs := make([]string, engines)
		for i, p := range ports {
			portStrs[i] = strconv.Itoa(p)
		}
		fmt.Printf("READY %s\n", strings.Join(portStrs, ","))
		_, _ = bufio.NewReader(os.Stdin).ReadBytes('\n')
		cancel()

	case "sub":
		replicas, err := strconv.Atoi(os.Getenv("EVAL_REPLICAS"))
		require.NoError(t, err)
		portsRaw := strings.Split(os.Getenv("EVAL_PORTS"), ",")
		ports := make([]int, len(portsRaw))
		for i, s := range portsRaw {
			ports[i], err = strconv.Atoi(s)
			require.NoError(t, err)
		}

		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		var connected atomic.Int64
		target := int64(replicas * len(ports))
		for range replicas {
			for _, port := range ports {
				go func(p int) {
					sock := zmq4.NewSub(ctx, zmq4.WithDialerTimeout(2*time.Second), zmq4.WithDialerMaxRetries(0))
					defer func() { _ = sock.Close() }()
					if sock.Dial(fmt.Sprintf("tcp://127.0.0.1:%d", p)) != nil {
						return
					}
					if sock.SetOption(zmq4.OptionSubscribe, "load") != nil {
						return
					}
					first := true
					for ctx.Err() == nil {
						if _, err := sock.Recv(); err != nil {
							return
						}
						if first {
							first = false
							connected.Add(1)
						}
					}
				}(port)
			}
		}
		for connected.Load() < target {
			time.Sleep(10 * time.Millisecond)
		}
		fmt.Println("READY")
		_, _ = bufio.NewReader(os.Stdin).ReadBytes('\n')
		cancel()
	}
	os.Exit(0)
}

func startEvalExternalPubs(tb testing.TB, engines int, interval time.Duration) ([]int, func()) {
	tb.Helper()
	cmd := exec.Command(os.Args[0], "-test.run=^TestLoadSnapshotEvalHelper$")
	cmd.Env = append(os.Environ(),
		"LOADSNAPSHOT_EVAL_HELPER=pub",
		fmt.Sprintf("EVAL_ENGINES=%d", engines),
		fmt.Sprintf("EVAL_INTERVAL_MS=%d", interval.Milliseconds()),
	)
	stdin, err := cmd.StdinPipe()
	require.NoError(tb, err)
	stdout, err := cmd.StdoutPipe()
	require.NoError(tb, err)
	require.NoError(tb, cmd.Start())

	sc := bufio.NewScanner(stdout)
	sc.Buffer(make([]byte, 2*1024*1024), 2*1024*1024)
	var ports []int
	for sc.Scan() {
		line := sc.Text()
		if strings.HasPrefix(line, "READY ") {
			for _, s := range strings.Split(strings.TrimPrefix(line, "READY "), ",") {
				p, perr := strconv.Atoi(s)
				require.NoError(tb, perr)
				ports = append(ports, p)
			}
			break
		}
	}
	require.Len(tb, ports, engines, "external pub helper failed to start")
	return ports, func() {
		_, _ = stdin.Write([]byte("\n"))
		_ = stdin.Close()
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
	}
}

func startEvalExternalSubs(tb testing.TB, replicas int, ports []int) func() {
	tb.Helper()
	portStrs := make([]string, len(ports))
	for i, p := range ports {
		portStrs[i] = strconv.Itoa(p)
	}
	cmd := exec.Command(os.Args[0], "-test.run=^TestLoadSnapshotEvalHelper$")
	cmd.Env = append(os.Environ(),
		"LOADSNAPSHOT_EVAL_HELPER=sub",
		fmt.Sprintf("EVAL_REPLICAS=%d", replicas),
		"EVAL_PORTS="+strings.Join(portStrs, ","),
	)
	stdin, err := cmd.StdinPipe()
	require.NoError(tb, err)
	stdout, err := cmd.StdoutPipe()
	require.NoError(tb, err)
	require.NoError(tb, cmd.Start())

	sc := bufio.NewScanner(stdout)
	ready := false
	for sc.Scan() {
		if strings.TrimSpace(sc.Text()) == "READY" {
			ready = true
			break
		}
	}
	require.True(tb, ready, "external sub helper failed to connect")
	return func() {
		_, _ = stdin.Write([]byte("\n"))
		_ = stdin.Close()
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
	}
}

// --- Codec variants: default gob, compact GobEncoder/GobDecoder, and raw binary ---

// evalReplicatedSnapshot mirrors core-metrics-extractor's #5891 wire struct:
// OwnershipSingleOwner + EncodedValue + default encoding/gob reflection codec.
type evalReplicatedSnapshot struct {
	Publisher string
	Replica   string
	Endpoint  string
	Sequence  uint64
	Age       time.Duration
	Snapshot  attrloadsnapshot.LoadSnapshot

	observed time.Time
	encMu    sync.Mutex
	encoded  []byte
}

var _ fwkdl.EncodedValue = (*evalReplicatedSnapshot)(nil)

func (r *evalReplicatedSnapshot) Clone() fwkdl.Cloneable { return r }

func (r *evalReplicatedSnapshot) Encoded() ([]byte, error) {
	r.encMu.Lock()
	defer r.encMu.Unlock()
	if r.Sequence == 0 && r.encoded != nil {
		return r.encoded, nil
	}
	age := time.Duration(0)
	if r.Sequence != 0 {
		age = time.Since(r.observed)
		if r.encoded != nil && age < max(time.Second, 2*r.Age) {
			return r.encoded, nil
		}
	}
	r.Age = age
	var buf bytes.Buffer
	if err := gob.NewEncoder(&buf).Encode(r); err != nil {
		return nil, err
	}
	r.encoded = buf.Bytes()
	return r.encoded, nil
}

func (r *evalReplicatedSnapshot) observedAt(at time.Time) *evalReplicatedSnapshot {
	if r.observed.Equal(at) {
		return r
	}
	return &evalReplicatedSnapshot{
		Publisher: r.Publisher,
		Replica:   r.Replica,
		Endpoint:  r.Endpoint,
		Sequence:  r.Sequence,
		Age:       r.Age,
		Snapshot:  r.Snapshot,
		observed:  at,
	}
}

func marshalBinaryWire(publisher, replica, endpoint string, seq uint64, age time.Duration, sn *attrloadsnapshot.LoadSnapshot) []byte {
	buf := make([]byte, 0, 192)
	appendStr := func(s string) {
		buf = binary.AppendUvarint(buf, uint64(len(s)))
		buf = append(buf, s...)
	}
	appendStr(publisher)
	appendStr(replica)
	appendStr(endpoint)
	buf = binary.AppendUvarint(buf, seq)
	buf = binary.AppendVarint(buf, int64(age))
	buf = binary.AppendUvarint(buf, sn.Sequence)
	buf = binary.AppendUvarint(buf, uint64(sn.Present))
	buf = binary.AppendVarint(buf, sn.RunningReqs)
	buf = binary.AppendVarint(buf, sn.WaitingReqs)
	buf = binary.AppendVarint(buf, sn.KVUsedTokens)
	buf = binary.AppendVarint(buf, sn.KVMaxTokens)
	buf = binary.LittleEndian.AppendUint64(buf, math.Float64bits(sn.KVCacheUsage))
	buf = binary.AppendVarint(buf, int64(sn.DPRank))
	buf = binary.AppendVarint(buf, sn.WaitingUncachedTokens)
	buf = binary.AppendVarint(buf, sn.TotalTokens)
	buf = binary.AppendVarint(buf, sn.MaxRunningReqs)
	buf = binary.AppendVarint(buf, sn.TotalPrefillUncachedTokens)
	buf = binary.AppendVarint(buf, sn.TotalPrefillBusyMicros)
	buf = binary.AppendVarint(buf, sn.TotalPrefillSteps)
	buf = binary.AppendVarint(buf, sn.WaitingPrefetchTokens)
	buf = binary.AppendVarint(buf, sn.TotalPrefetchTokens)
	buf = binary.AppendVarint(buf, sn.TotalPrefetchBusyMicros)
	buf = binary.AppendVarint(buf, sn.TotalPrefetchReqs)
	buf = binary.AppendVarint(buf, sn.TotalDecodeSteps)
	buf = binary.AppendVarint(buf, sn.TotalDecodeBusyMicros)
	return buf
}

func unmarshalBinaryWire(data []byte, publisher, replica, endpoint *string, seq *uint64, age *time.Duration, sn *attrloadsnapshot.LoadSnapshot) error {
	pos := 0
	readU := func() (uint64, error) {
		v, n := binary.Uvarint(data[pos:])
		if n <= 0 {
			return 0, errors.New("corrupt uvarint")
		}
		pos += n
		return v, nil
	}
	readI := func() (int64, error) {
		v, n := binary.Varint(data[pos:])
		if n <= 0 {
			return 0, errors.New("corrupt varint")
		}
		pos += n
		return v, nil
	}
	readStr := func() (string, error) {
		ln, err := readU()
		if err != nil || pos+int(ln) > len(data) {
			return "", errors.New("corrupt string")
		}
		s := string(data[pos : pos+int(ln)])
		pos += int(ln)
		return s, nil
	}
	var err error
	if *publisher, err = readStr(); err != nil {
		return err
	}
	if *replica, err = readStr(); err != nil {
		return err
	}
	if *endpoint, err = readStr(); err != nil {
		return err
	}
	if *seq, err = readU(); err != nil {
		return err
	}
	ageNs, err := readI()
	if err != nil {
		return err
	}
	*age = time.Duration(ageNs)
	if sn.Sequence, err = readU(); err != nil {
		return err
	}
	mask, err := readU()
	if err != nil {
		return err
	}
	sn.Present = attrloadsnapshot.FieldMask(mask)
	if sn.RunningReqs, err = readI(); err != nil {
		return err
	}
	if sn.WaitingReqs, err = readI(); err != nil {
		return err
	}
	if sn.KVUsedTokens, err = readI(); err != nil {
		return err
	}
	if sn.KVMaxTokens, err = readI(); err != nil {
		return err
	}
	if pos+8 > len(data) {
		return errors.New("corrupt float64")
	}
	sn.KVCacheUsage = math.Float64frombits(binary.LittleEndian.Uint64(data[pos : pos+8]))
	pos += 8
	dpRank, err := readI()
	if err != nil {
		return err
	}
	sn.DPRank = int(dpRank)
	if sn.WaitingUncachedTokens, err = readI(); err != nil {
		return err
	}
	if sn.TotalTokens, err = readI(); err != nil {
		return err
	}
	if sn.MaxRunningReqs, err = readI(); err != nil {
		return err
	}
	if sn.TotalPrefillUncachedTokens, err = readI(); err != nil {
		return err
	}
	if sn.TotalPrefillBusyMicros, err = readI(); err != nil {
		return err
	}
	if sn.TotalPrefillSteps, err = readI(); err != nil {
		return err
	}
	if sn.WaitingPrefetchTokens, err = readI(); err != nil {
		return err
	}
	if sn.TotalPrefetchTokens, err = readI(); err != nil {
		return err
	}
	if sn.TotalPrefetchBusyMicros, err = readI(); err != nil {
		return err
	}
	if sn.TotalPrefetchReqs, err = readI(); err != nil {
		return err
	}
	if sn.TotalDecodeSteps, err = readI(); err != nil {
		return err
	}
	if sn.TotalDecodeBusyMicros, err = readI(); err != nil {
		return err
	}
	return nil
}

// evalCompactReplicatedSnapshot implements standard gob.GobEncoder/GobDecoder
// with unexported fields (so encoding/gob omits struct type descriptors from
// the wire payload) to measure the maximum improvement achievable with zero
// changes to upstream crossreplica.DecodeValue.
type evalCompactReplicatedSnapshot struct {
	publisher string
	replica   string
	endpoint  string
	sequence  uint64
	age       time.Duration
	snapshot  attrloadsnapshot.LoadSnapshot

	observed time.Time
	encMu    sync.Mutex
	encoded  []byte
}

var (
	_ fwkdl.EncodedValue = (*evalCompactReplicatedSnapshot)(nil)
	_ gob.GobEncoder     = (*evalCompactReplicatedSnapshot)(nil)
	_ gob.GobDecoder     = (*evalCompactReplicatedSnapshot)(nil)
)

func (r *evalCompactReplicatedSnapshot) Clone() fwkdl.Cloneable { return r }

func (r *evalCompactReplicatedSnapshot) GobEncode() ([]byte, error) {
	return marshalBinaryWire(r.publisher, r.replica, r.endpoint, r.sequence, r.age, &r.snapshot), nil
}

func (r *evalCompactReplicatedSnapshot) GobDecode(data []byte) error {
	return unmarshalBinaryWire(data, &r.publisher, &r.replica, &r.endpoint, &r.sequence, &r.age, &r.snapshot)
}

func (r *evalCompactReplicatedSnapshot) Encoded() ([]byte, error) {
	r.encMu.Lock()
	defer r.encMu.Unlock()
	if r.sequence == 0 && r.encoded != nil {
		return r.encoded, nil
	}
	age := time.Duration(0)
	if r.sequence != 0 {
		age = time.Since(r.observed)
		if r.encoded != nil && age < max(time.Second, 2*r.age) {
			return r.encoded, nil
		}
	}
	r.age = age
	var buf bytes.Buffer
	if err := gob.NewEncoder(&buf).Encode(r); err != nil {
		return nil, err
	}
	r.encoded = buf.Bytes()
	return r.encoded, nil
}

func (r *evalCompactReplicatedSnapshot) observedAt(at time.Time) *evalCompactReplicatedSnapshot {
	if r.observed.Equal(at) {
		return r
	}
	return &evalCompactReplicatedSnapshot{
		publisher: r.publisher,
		replica:   r.replica,
		endpoint:  r.endpoint,
		sequence:  r.sequence,
		age:       r.age,
		snapshot:  r.snapshot,
		observed:  at,
	}
}

// --- Prototype single-owner sharded load-snapshot-source with exact receive-path parity ---

type evalIdentifiedPeers struct {
	peers []fwkdl.PeerMetadata
	self  fwkdl.ID
}

func (p evalIdentifiedPeers) Peers() []fwkdl.PeerMetadata { return p.peers }
func (p evalIdentifiedPeers) SelfID() fwkdl.ID            { return p.self }

func evalLocalReplicas(tb testing.TB, n int) []fwkdl.PeerMetadata {
	tb.Helper()
	lns := make([]net.Listener, n)
	replicas := make([]fwkdl.PeerMetadata, n)
	for i := range n {
		ln, err := net.Listen("tcp", "127.0.0.1:0")
		require.NoError(tb, err)
		lns[i] = ln
		pStr := strconv.Itoa(ln.Addr().(*net.TCPAddr).Port)
		replicas[i] = fwkdl.PeerMetadata{
			ID:      fwkdl.ID{Namespace: "router", Name: "epp-" + strconv.Itoa(i) + "-" + pStr},
			Address: "127.0.0.1",
			Port:    pStr,
		}
	}
	for _, ln := range lns {
		_ = ln.Close()
	}
	return replicas
}

func evalDecodeLoadStatFrames(frames [][]byte, observedAt time.Time, ttl time.Duration) (*attrloadsnapshot.LoadSnapshot, bool) {
	if len(frames) < 3 || len(frames[1]) != 8 {
		return nil, false
	}
	seq := binary.BigEndian.Uint64(frames[1])
	dec := msgpack.GetDecoder()
	defer msgpack.PutDecoder(dec)
	var reader bytes.Reader
	reader.Reset(frames[2])
	dec.Reset(&reader)

	arrLen, err := dec.DecodeArrayLen()
	if err != nil || arrLen < 6 {
		return nil, false
	}
	tag, err := dec.DecodeString()
	if err != nil || tag != "LoadStat" {
		return nil, false
	}
	var vals [17]int64
	n := min(arrLen-1, 17)
	for i := range n {
		v, err := dec.DecodeInt64()
		if err != nil {
			return nil, false
		}
		vals[i] = v
	}
	kvUsage := 0.0
	if vals[3] > 0 {
		kvUsage = min(max(float64(vals[2])/float64(vals[3]), 0), 1)
	}
	return &attrloadsnapshot.LoadSnapshot{
		ObservedAt:                 observedAt,
		StalenessTTL:               ttl,
		Sequence:                   seq,
		Present:                    attrloadsnapshot.FieldRunningReqs | attrloadsnapshot.FieldWaitingReqs | attrloadsnapshot.FieldKVUsedTokens | attrloadsnapshot.FieldKVMaxTokens | attrloadsnapshot.FieldKVCacheUsage | attrloadsnapshot.FieldDPRank | attrloadsnapshot.FieldWaitingUncachedTokens | attrloadsnapshot.FieldTotalTokens | attrloadsnapshot.FieldMaxRunningReqs,
		RunningReqs:                vals[0],
		WaitingReqs:                vals[1],
		KVUsedTokens:               vals[2],
		KVMaxTokens:                vals[3],
		KVCacheUsage:               kvUsage,
		DPRank:                     int(vals[4]),
		WaitingUncachedTokens:      vals[5],
		TotalTokens:                vals[6],
		MaxRunningReqs:             vals[7],
		TotalPrefillUncachedTokens: vals[8],
		TotalPrefillBusyMicros:     vals[9],
		TotalPrefillSteps:          vals[13],
		TotalDecodeSteps:           vals[14],
		TotalDecodeBusyMicros:      vals[15],
	}, true
}

// evalMailbox mirrors loadsnapshot.Source's single-slot conflating mailbox so
// goroutine count and receive-path structure match production 1:1.
type evalMailbox struct {
	mu       sync.Mutex
	latest   [][]byte
	hasFrame bool
	ready    chan struct{}
	closed   bool
	closeErr error
}

func newEvalMailbox() *evalMailbox {
	return &evalMailbox{ready: make(chan struct{}, 1)}
}

func (m *evalMailbox) push(frames [][]byte) {
	m.mu.Lock()
	if m.closed {
		m.mu.Unlock()
		return
	}
	m.latest = frames
	m.hasFrame = true
	m.mu.Unlock()
	select {
	case m.ready <- struct{}{}:
	default:
	}
}

func (m *evalMailbox) closeWithErr(err error) {
	m.mu.Lock()
	if !m.closed {
		m.closed = true
		m.closeErr = err
	}
	m.mu.Unlock()
	select {
	case m.ready <- struct{}{}:
	default:
	}
}

func (m *evalMailbox) pop() ([][]byte, bool, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.hasFrame {
		f := m.latest
		m.latest = nil
		m.hasFrame = false
		return f, true, nil
	}
	if m.closed {
		return nil, false, m.closeErr
	}
	return nil, false, nil
}

type evalSnapReceipt struct {
	replica  string
	sequence uint64
	observed time.Time
}

type evalShardedSub struct {
	id         string
	key        string
	zmqAddr    string
	endpoint   fwkdl.Endpoint
	added      time.Time
	retired    atomic.Bool
	latest     atomic.Pointer[attrloadsnapshot.LoadSnapshot]
	published  atomic.Pointer[fwkdl.Cloneable]
	mu         sync.Mutex
	dialCancel context.CancelFunc
	dialing    bool
	receiptMu  sync.Mutex
	receipts   map[string]evalSnapReceipt
}

type evalShardedConfig struct {
	fallback    time.Duration
	staggerStep time.Duration // 0 = uniform fallback (reproduces #6110 thundering herd); >0 = rank-staggered failover
	ttl         time.Duration
	compactGob  bool
}

type evalShardedLoadSnapshotSource struct {
	typedName           fwkplugin.TypedName
	parentCtx           context.Context
	publisherID         string
	pubSeq              atomic.Uint64
	loadSnapshotDataKey fwkplugin.DataKey
	slot                *fwkdl.Slot[*fwkdl.DynamicAttribute]
	cfg                 evalShardedConfig
	peers               fwkdl.PeerSource
	selfID              string
	activeConns         atomic.Int64
	onConnDelta         func(delta int64)
	decodes             atomic.Int64
	imports             atomic.Int64

	mu   sync.RWMutex
	subs map[string]*evalShardedSub
	wg   sync.WaitGroup
}

var (
	_ fwkdl.EndpointExtractor       = (*evalShardedLoadSnapshotSource)(nil)
	_ fwkdl.Registrant              = (*evalShardedLoadSnapshotSource)(nil)
	_ fwkdl.CrossReplicaContributor = (*evalShardedLoadSnapshotSource)(nil)
	_ fwkdl.CrossReplicaImporter    = (*evalShardedLoadSnapshotSource)(nil)
)

func newEvalShardedLoadSnapshotSource(ctx context.Context, name string, peers fwkdl.PeerSource, cfg evalShardedConfig, onConnDelta func(int64)) *evalShardedLoadSnapshotSource {
	dk := attrloadsnapshot.LoadSnapshotDataKey.WithNonEmptyProducerName(name)
	s := &evalShardedLoadSnapshotSource{
		typedName:           fwkplugin.TypedName{Type: attrloadsnapshot.LoadSnapshotSourceType, Name: name},
		parentCtx:           ctx,
		publisherID:         uuid.NewString(),
		loadSnapshotDataKey: dk,
		slot:                fwkdl.NewSlot[*fwkdl.DynamicAttribute](dk),
		cfg:                 cfg,
		peers:               peers,
		selfID:              peers.SelfID().String(),
		onConnDelta:         onConnDelta,
		subs:                make(map[string]*evalShardedSub),
	}
	s.wg.Add(1)
	go func() {
		defer s.wg.Done()
		s.watchdogLoop()
	}()
	return s
}

func (s *evalShardedLoadSnapshotSource) TypedName() fwkplugin.TypedName { return s.typedName }

func (s *evalShardedLoadSnapshotSource) RegisterDependencies(r fwkdl.Registrar) error {
	return r.Register(fwkdl.PendingRegistration{
		Owner:      s.TypedName(),
		SourceType: sourcenotifications.EndpointNotificationSourceType,
		Extractor:  s,
		DefaultSource: sourcenotifications.NewEndpointDataSource(
			sourcenotifications.EndpointNotificationSourceType,
			sourcenotifications.EndpointNotificationSourceType,
		),
	})
}

func evalRendezvousHash(key, replica string) uint64 {
	var d xxhash.Digest
	_, _ = d.WriteString(key)
	_, _ = d.WriteString("\x00")
	_, _ = d.WriteString(replica)
	return d.Sum64()
}

func (s *evalShardedLoadSnapshotSource) shouldDial(sub *evalShardedSub, peerIDs []string, now time.Time) bool {
	own := evalRendezvousHash(sub.key, s.selfID)
	ranksBefore := func(replica string) bool {
		h := evalRendezvousHash(sub.key, replica)
		return h < own || (h == own && replica < s.selfID)
	}
	rank := 0
	for _, p := range peerIDs {
		if ranksBefore(p) {
			rank++
		}
	}
	if rank == 0 {
		return true
	}
	// Stagger non-owner takeover by rank when staggerStep > 0 to avoid R-1
	// replicas dialing the same engine simultaneously on owner crash.
	deadline := s.cfg.fallback + time.Duration(rank-1)*s.cfg.staggerStep
	if snap := sub.latest.Load(); snap != nil && now.Sub(snap.ObservedAt) > 2*deadline && now.Sub(sub.added) > 2*deadline {
		return true
	}
	last := sub.added
	sub.receiptMu.Lock()
	for _, rc := range sub.receipts {
		if rc.observed.After(last) && rc.replica != "" && ranksBefore(rc.replica) {
			last = rc.observed
		}
	}
	sub.receiptMu.Unlock()
	return now.Sub(last) > deadline
}

func (s *evalShardedLoadSnapshotSource) watchdogLoop() {
	ticker := time.NewTicker(10 * time.Millisecond)
	defer ticker.Stop()
	for {
		select {
		case <-s.parentCtx.Done():
			return
		case now := <-ticker.C:
			rawPeers := s.peers.Peers()
			peerIDs := make([]string, 0, len(rawPeers))
			for _, p := range rawPeers {
				peerIDs = append(peerIDs, p.ID.String())
			}
			s.mu.RLock()
			subs := make([]*evalShardedSub, 0, len(s.subs))
			for _, sub := range s.subs {
				subs = append(subs, sub)
			}
			s.mu.RUnlock()

			for _, sub := range subs {
				if sub.retired.Load() {
					continue
				}
				want := s.shouldDial(sub, peerIDs, now)
				sub.mu.Lock()
				if want && !sub.dialing && !sub.retired.Load() {
					dctx, cancel := context.WithCancel(s.parentCtx)
					sub.dialCancel, sub.dialing = cancel, true
					s.wg.Add(1)
					go func(sub *evalShardedSub, dctx context.Context) {
						defer s.wg.Done()
						s.runZMQSub(dctx, sub)
					}(sub, dctx)
				} else if !want && sub.dialing {
					sub.dialCancel()
					sub.dialCancel, sub.dialing = nil, false
					sub.published.Store(nil)
				}
				sub.mu.Unlock()
			}
		}
	}
}

func (s *evalShardedLoadSnapshotSource) runZMQSub(ctx context.Context, sub *evalShardedSub) {
	s.activeConns.Add(1)
	if s.onConnDelta != nil {
		s.onConnDelta(1)
	}
	defer func() {
		s.activeConns.Add(-1)
		if s.onConnDelta != nil {
			s.onConnDelta(-1)
		}
	}()
	for ctx.Err() == nil {
		s.subscribeOnce(ctx, sub)
		if ctx.Err() != nil {
			return
		}
		select {
		case <-ctx.Done():
			return
		case <-time.After(20 * time.Millisecond):
		}
	}
}

// subscribeOnce mirrors sourceloadsnapshot.Source.subscribeOnce (dedicated
// reader goroutine + single-slot conflating mailbox + idle timer) for exact
// goroutine and hot-path parity.
func (s *evalShardedLoadSnapshotSource) subscribeOnce(ctx context.Context, sub *evalShardedSub) {
	connCtx, connCancel := context.WithCancel(ctx)
	sock := zmq4.NewSub(connCtx, zmq4.WithDialerTimeout(2*time.Second), zmq4.WithDialerMaxRetries(0))
	var readerDone chan struct{}
	defer func() {
		connCancel()
		_ = sock.Close()
		if readerDone != nil {
			<-readerDone
		}
	}()
	if sock.Dial(sub.zmqAddr) != nil || sock.SetOption(zmq4.OptionSubscribe, "load") != nil {
		return
	}

	mailbox := newEvalMailbox()
	readerDone = make(chan struct{})
	go func() {
		defer close(readerDone)
		for {
			msg, err := sock.Recv()
			if err != nil {
				mailbox.closeWithErr(err)
				return
			}
			mailbox.push(msg.Frames)
		}
	}()

	idleTimeout := max(5*s.cfg.ttl, 15*time.Second)
	idleTimer := time.NewTimer(idleTimeout)
	defer idleTimer.Stop()

	for {
		frames, ok, recvErr := mailbox.pop()
		if !ok {
			if recvErr != nil {
				return
			}
			select {
			case <-ctx.Done():
				return
			case <-mailbox.ready:
				continue
			case <-idleTimer.C:
				return
			}
		}
		idleTimer.Reset(idleTimeout)

		now := time.Now()
		snap, decoded := evalDecodeLoadStatFrames(frames, now, s.cfg.ttl)
		if !decoded {
			continue
		}
		s.decodes.Add(1)
		if sub.retired.Load() {
			return
		}
		sub.latest.Store(snap)
		var pubVal fwkdl.Cloneable
		if s.cfg.compactGob {
			pubVal = &evalCompactReplicatedSnapshot{
				publisher: s.publisherID,
				replica:   s.selfID,
				endpoint:  sub.id,
				sequence:  s.pubSeq.Add(1),
				snapshot:  *snap,
				observed:  now,
			}
		} else {
			pubVal = &evalReplicatedSnapshot{
				Publisher: s.publisherID,
				Replica:   s.selfID,
				Endpoint:  sub.id,
				Sequence:  s.pubSeq.Add(1),
				Snapshot:  *snap,
				observed:  now,
			}
		}
		sub.published.Store(&pubVal)
	}
}

func (s *evalShardedLoadSnapshotSource) Extract(_ context.Context, ev fwkdl.EndpointEvent) error {
	if ev.Endpoint == nil || ev.Endpoint.GetMetadata() == nil {
		return nil
	}
	md := ev.Endpoint.GetMetadata()
	id := md.ID.String()
	switch ev.Type {
	case fwkdl.EventAddOrUpdate:
		port := 1 + md.GetRankIndex()
		sub := &evalShardedSub{
			id:       id,
			key:      fmt.Sprintf("%s:%d", md.Address, port),
			zmqAddr:  fmt.Sprintf("tcp://%s:%d", md.Address, port),
			endpoint: ev.Endpoint,
			added:    time.Now(),
			receipts: make(map[string]evalSnapReceipt),
		}
		s.mu.Lock()
		if old, ok := s.subs[id]; ok {
			old.retired.Store(true)
			old.mu.Lock()
			if old.dialCancel != nil {
				old.dialCancel()
			}
			old.mu.Unlock()
		}
		s.subs[id] = sub
		s.slot.Put(ev.Endpoint.GetAttributes(), &fwkdl.DynamicAttribute{
			Get: func() fwkdl.Cloneable {
				if sub.retired.Load() {
					return nil
				}
				if sn := sub.latest.Load(); sn != nil {
					return sn
				}
				return nil
			},
		})
		s.mu.Unlock()

		rawPeers := s.peers.Peers()
		peerIDs := make([]string, 0, len(rawPeers))
		for _, p := range rawPeers {
			peerIDs = append(peerIDs, p.ID.String())
		}
		if s.shouldDial(sub, peerIDs, time.Now()) {
			sub.mu.Lock()
			if !sub.dialing && !sub.retired.Load() {
				dctx, cancel := context.WithCancel(s.parentCtx)
				sub.dialCancel, sub.dialing = cancel, true
				s.wg.Add(1)
				go func() {
					defer s.wg.Done()
					s.runZMQSub(dctx, sub)
				}()
			}
			sub.mu.Unlock()
		}
	case fwkdl.EventDelete:
		s.mu.Lock()
		if cur, ok := s.subs[id]; ok && cur.endpoint == ev.Endpoint {
			delete(s.subs, id)
			cur.retired.Store(true)
			cur.mu.Lock()
			if cur.dialCancel != nil {
				cur.dialCancel()
			}
			cur.mu.Unlock()
		}
		s.mu.Unlock()
	}
	return nil
}

func (s *evalShardedLoadSnapshotSource) CrossReplicaState() fwkdl.CrossReplicaSpec {
	return fwkdl.CrossReplicaSpec{
		StateKey:  fwkdl.StateKey("loadsnapshot:" + s.typedName.Name),
		Ownership: fwkdl.OwnershipSingleOwner,
		Read:      s.readForSync,
		Aggregate: s.aggregate,
	}
}

func (s *evalShardedLoadSnapshotSource) readForSync(endpointID string) fwkdl.Cloneable {
	s.mu.RLock()
	sub := s.subs[endpointID]
	s.mu.RUnlock()
	if sub == nil || sub.retired.Load() {
		return nil
	}
	if p := sub.published.Load(); p != nil {
		return *p
	}
	return nil
}

func (s *evalShardedLoadSnapshotSource) recordPeerReceipt(endpointID, publisher, replica string, seq uint64, age time.Duration, now time.Time) (time.Time, bool) {
	s.mu.RLock()
	sub := s.subs[endpointID]
	s.mu.RUnlock()
	if sub == nil {
		return time.Time{}, false
	}
	sub.receiptMu.Lock()
	defer sub.receiptMu.Unlock()
	if r, exists := sub.receipts[publisher]; exists && seq <= r.sequence {
		return r.observed, seq == r.sequence
	}
	obs := now.Add(-max(age, 0))
	sub.receipts[publisher] = evalSnapReceipt{
		replica:  replica,
		sequence: seq,
		observed: obs,
	}
	return obs, true
}

func (s *evalShardedLoadSnapshotSource) aggregate(values []any) any {
	now := time.Now()
	if s.cfg.compactGob {
		best := &evalCompactReplicatedSnapshot{}
		for _, v := range values {
			in, ok := v.(*evalCompactReplicatedSnapshot)
			if !ok || in == nil || in.sequence == 0 {
				continue
			}
			obs := in.observed
			if in.publisher != s.publisherID {
				var keep bool
				obs, keep = s.recordPeerReceipt(in.endpoint, in.publisher, in.replica, in.sequence, in.age, now)
				if !keep {
					continue
				}
			}
			if best.sequence == 0 || obs.After(best.observed) {
				best = in.observedAt(obs)
			}
		}
		return best
	}

	best := &evalReplicatedSnapshot{}
	for _, v := range values {
		in, ok := v.(*evalReplicatedSnapshot)
		if !ok || in == nil || in.Sequence == 0 {
			continue
		}
		obs := in.observed
		if in.Publisher != s.publisherID {
			var keep bool
			obs, keep = s.recordPeerReceipt(in.Endpoint, in.Publisher, in.Replica, in.Sequence, in.Age, now)
			if !keep {
				continue
			}
		}
		if best.Sequence == 0 || obs.After(best.observed) {
			best = in.observedAt(obs)
		}
	}
	return best
}

var errEvalSnapNotReady = errors.New("loadsnapshot: endpoint not registered yet")

func (s *evalShardedLoadSnapshotSource) ImportCrossReplica(_ context.Context, endpointID string, peer any) error {
	var (
		seq      uint64
		observed time.Time
		sn       attrloadsnapshot.LoadSnapshot
	)
	switch in := peer.(type) {
	case *evalReplicatedSnapshot:
		if in == nil || in.Sequence == 0 {
			return nil
		}
		seq, observed, sn = in.Sequence, in.observed, in.Snapshot
	case *evalCompactReplicatedSnapshot:
		if in == nil || in.sequence == 0 {
			return nil
		}
		seq, observed, sn = in.sequence, in.observed, in.snapshot
	default:
		return fmt.Errorf("unexpected peer snapshot type %T", peer)
	}
	if seq == 0 {
		return nil
	}
	s.mu.RLock()
	sub := s.subs[endpointID]
	s.mu.RUnlock()
	if sub == nil {
		return errEvalSnapNotReady
	}
	if sub.retired.Load() {
		return nil
	}
	sn.ObservedAt = observed
	sn.StalenessTTL = s.cfg.ttl
	if cur := sub.latest.Load(); cur == nil || sn.ObservedAt.After(cur.ObservedAt) {
		if cur == nil || sn.Sequence != cur.Sequence {
			s.imports.Add(1)
		}
		sub.latest.Store(&sn)
	}
	if own := sub.published.Load(); own != nil {
		var ownObs time.Time
		switch o := (*own).(type) {
		case *evalReplicatedSnapshot:
			ownObs = o.observed
		case *evalCompactReplicatedSnapshot:
			ownObs = o.observed
		}
		if observed.After(ownObs) {
			sub.published.Store(nil)
		}
	}
	return nil
}

type evalFleet struct {
	endpoints      [][]fwkdl.Endpoint
	cancels        []context.CancelFunc
	shardedSrcs    []*evalShardedLoadSnapshotSource
	stopPubs       func()
	sharded        bool
	replicas       int
	engines        int
	liveFleetConns atomic.Int64
	peakFleetConns atomic.Int64
}

func (f *evalFleet) recordConnDelta(delta int64) {
	cur := f.liveFleetConns.Add(delta)
	for {
		pk := f.peakFleetConns.Load()
		if cur <= pk || f.peakFleetConns.CompareAndSwap(pk, cur) {
			return
		}
	}
}

func (f *evalFleet) resetPeakConns() {
	f.peakFleetConns.Store(f.liveFleetConns.Load())
}

func newEvalFleet(tb testing.TB, replicas, engines int, pushInterval, syncInterval time.Duration, sharded bool, protocol string, compactGob bool, staggerStep time.Duration) *evalFleet {
	tb.Helper()
	ports, stopPubs := startEvalExternalPubs(tb, engines, pushInterval)
	peers := evalLocalReplicas(tb, replicas)
	fallback := max(2*pushInterval, pushInterval+2*syncInterval)

	f := &evalFleet{
		endpoints: make([][]fwkdl.Endpoint, replicas),
		cancels:   make([]context.CancelFunc, replicas),
		stopPubs:  stopPubs,
		sharded:   sharded,
		replicas:  replicas,
		engines:   engines,
	}

	for i, self := range peers {
		ctx, cancel := context.WithCancel(logr.NewContext(context.Background(), logr.Discard()))
		f.cancels[i] = cancel
		handle := fwkplugin.NewEppHandle(ctx, nil)
		r := NewRuntime(50 * time.Millisecond)

		if sharded {
			ps := evalIdentifiedPeers{peers: slices.Delete(slices.Clone(peers), i, i+1), self: self.ID}
			syncerParams := fmt.Sprintf(`{"port": %q, "protocolVersion": %q, "stateTTL": "5s"}`, self.Port, protocol)
			sp, err := p2p.P2PSyncerFactory("p2p", json.NewDecoder(strings.NewReader(syncerParams)), handle)
			require.NoError(tb, err)
			syncer := sp.(*p2p.P2PSyncer)
			syncer.SetPeerSource(ps)

			src := newEvalShardedLoadSnapshotSource(ctx, attrloadsnapshot.LoadSnapshotSourceType, ps, evalShardedConfig{
				fallback:    fallback,
				staggerStep: staggerStep,
				ttl:         5 * time.Second,
				compactGob:  compactGob,
			}, f.recordConnDelta)
			f.shardedSrcs = append(f.shardedSrcs, src)
			require.NoError(tb, src.RegisterDependencies(r))
			require.NoError(tb, r.Configure(&Config{Syncer: syncer, SyncInterval: syncInterval}, logr.Discard()))
			require.NoError(tb, r.StartCrossReplicaSync(ctx))
		} else {
			src := evalNewLocalSource(tb, ctx, 5*time.Second)
			require.NoError(tb, src.RegisterDependencies(r))
			require.NoError(tb, r.Configure(&Config{}, logr.Discard()))
		}

		for eIdx, port := range ports {
			ep := r.NewEndpoint(ctx, &fwkdl.EndpointMetadata{
				ID:        k8stypes.NamespacedName{Namespace: "ns", Name: "pod-" + strconv.Itoa(eIdx)},
				Address:   "127.0.0.1",
				Port:      "8000",
				RankIndex: port - 1,
			})
			require.NotNil(tb, ep)
			f.endpoints[i] = append(f.endpoints[i], ep)
		}
	}

	require.EventuallyWithT(tb, func(c *assert.CollectT) {
		assert.Less(c, f.oldest(0), 2*time.Second)
	}, 20*time.Second, 20*time.Millisecond, "all replicas receive initial LoadSnapshot for every engine")

	return f
}

func (f *evalFleet) oldest(first int) time.Duration {
	var worst time.Duration
	for _, eps := range f.endpoints[first:] {
		for _, ep := range eps {
			sn, ok := evalPeekSnap(ep, attrloadsnapshot.LoadSnapshotDataKey)
			if !ok || sn.ObservedAt.IsZero() {
				return time.Hour
			}
			worst = max(worst, time.Since(sn.ObservedAt))
		}
	}
	return worst
}

func (f *evalFleet) activeConns() int64 {
	if !f.sharded {
		return int64(f.replicas * f.engines)
	}
	return f.liveFleetConns.Load()
}

func (f *evalFleet) totalReceivedFrames() float64 {
	if f.sharded {
		var total int64
		for _, s := range f.shardedSrcs {
			total += s.decodes.Load() + s.imports.Load()
		}
		return float64(total)
	}
	rx, _ := evalReadLocalMetrics(attrloadsnapshot.LoadSnapshotSourceType)
	return rx
}

func (f *evalFleet) ownerDecodes() float64 {
	if f.sharded {
		var total int64
		for _, s := range f.shardedSrcs {
			total += s.decodes.Load()
		}
		return float64(total)
	}
	rx, _ := evalReadLocalMetrics(attrloadsnapshot.LoadSnapshotSourceType)
	return rx
}

func (f *evalFleet) close() {
	for _, c := range f.cancels {
		c()
	}
	for _, s := range f.shardedSrcs {
		s.wg.Wait()
	}
	f.stopPubs()
}

// TestShardedLoadSnapshotFailover verifies single-owner 1x ZMQ connection count,
// both default-gob and compact-gob codecs, and staggered rank-ordered takeover
// without an (R-1)x connection burst on owner crash.
func TestShardedLoadSnapshotFailover(t *testing.T) {
	for _, tc := range []struct {
		name        string
		compactGob  bool
		staggerStep time.Duration
	}{
		{"default-gob-staggered", false, 150 * time.Millisecond},
		{"compact-gob-staggered", true, 150 * time.Millisecond},
	} {
		t.Run(tc.name, func(t *testing.T) {
			const replicas, engines = 4, 12
			f := newEvalFleet(t, replicas, engines, 50*time.Millisecond, 20*time.Millisecond, true, "v2", tc.compactGob, tc.staggerStep)
			defer f.close()

			require.EventuallyWithT(t, func(c *assert.CollectT) {
				assert.Equal(c, int64(engines), f.activeConns())
				assert.Less(c, f.oldest(0), 300*time.Millisecond)
			}, 10*time.Second, 20*time.Millisecond)

			f.resetPeakConns()
			f.cancels[0]()
			crashed := time.Now()
			require.EventuallyWithT(t, func(c *assert.CollectT) {
				assert.Less(c, f.oldest(1), min(400*time.Millisecond, time.Since(crashed)))
				assert.Equal(c, int64(engines), f.activeConns())
			}, 10*time.Second, 20*time.Millisecond)
			assert.LessOrEqual(t, f.peakFleetConns.Load(), int64(engines+2), "staggered failover avoids (R-1)x thundering herd")
		})
	}
}

// BenchmarkLoadSnapshotCodecMicro isolates single-snapshot encode+decode cost
// across (1) default reflection gob (current main), (2) GobEncoder/GobDecoder
// (zero syncer changes), and (3) direct binary wire codec (~20-line fast path).
func BenchmarkLoadSnapshotCodecMicro(b *testing.B) {
	sample := attrloadsnapshot.LoadSnapshot{
		ObservedAt:                 time.Now(),
		StalenessTTL:               3 * time.Second,
		Sequence:                   42,
		Present:                    attrloadsnapshot.FieldRunningReqs | attrloadsnapshot.FieldWaitingReqs | attrloadsnapshot.FieldKVUsedTokens | attrloadsnapshot.FieldKVMaxTokens | attrloadsnapshot.FieldKVCacheUsage | attrloadsnapshot.FieldDPRank | attrloadsnapshot.FieldWaitingUncachedTokens | attrloadsnapshot.FieldTotalTokens | attrloadsnapshot.FieldMaxRunningReqs,
		RunningReqs:                4,
		WaitingReqs:                2,
		KVUsedTokens:               4000,
		KVMaxTokens:                16000,
		KVCacheUsage:               0.25,
		DPRank:                     1,
		WaitingUncachedTokens:      8192,
		TotalTokens:                12000,
		MaxRunningReqs:             128,
		TotalPrefillUncachedTokens: 500000,
		TotalPrefillBusyMicros:     900000,
		TotalPrefillSteps:          100,
		TotalDecodeSteps:           200,
		TotalDecodeBusyMicros:      300000,
	}

	b.Run("default-gob-decode", func(b *testing.B) {
		orig := &evalReplicatedSnapshot{
			Publisher: "pub-uuid-1234", Replica: "router/epp-0", Endpoint: "ns/pod-1",
			Sequence: 42, Age: 5 * time.Millisecond, Snapshot: sample, observed: time.Now(),
		}
		raw, err := orig.Encoded()
		require.NoError(b, err)
		b.ReportAllocs()
		b.ResetTimer()
		for range b.N {
			var dst evalReplicatedSnapshot
			if err := gob.NewDecoder(bytes.NewReader(raw)).Decode(&dst); err != nil {
				b.Fatal(err)
			}
		}
		b.ReportMetric(float64(len(raw)), "wire-bytes")
	})

	b.Run("compact-gob-decode", func(b *testing.B) {
		orig := &evalCompactReplicatedSnapshot{
			publisher: "pub-uuid-1234", replica: "router/epp-0", endpoint: "ns/pod-1",
			sequence: 42, age: 5 * time.Millisecond, snapshot: sample, observed: time.Now(),
		}
		raw, err := orig.Encoded()
		require.NoError(b, err)
		b.ReportAllocs()
		b.ResetTimer()
		for range b.N {
			var dst evalCompactReplicatedSnapshot
			if err := gob.NewDecoder(bytes.NewReader(raw)).Decode(&dst); err != nil {
				b.Fatal(err)
			}
		}
		b.ReportMetric(float64(len(raw)), "wire-bytes")
	})

	b.Run("raw-binary-decode", func(b *testing.B) {
		raw := marshalBinaryWire("pub-uuid-1234", "router/epp-0", "ns/pod-1", 42, 5*time.Millisecond, &sample)
		b.ReportAllocs()
		b.ResetTimer()
		for range b.N {
			var pub, rep, ep string
			var seq uint64
			var age time.Duration
			var sn attrloadsnapshot.LoadSnapshot
			if err := unmarshalBinaryWire(raw, &pub, &rep, &ep, &seq, &age, &sn); err != nil {
				b.Fatal(err)
			}
		}
		b.ReportMetric(float64(len(raw)), "wire-bytes")
	})
}

// BenchmarkLoadSnapshotLocalLinearity measures pure single-EPP local-only CPU,
// allocation rate, GC pauses, FD count, verified rx-frames/s, and zero-alloc
// snapshot age across N=100..2000 and push intervals 50ms/100ms/200ms.
func BenchmarkLoadSnapshotLocalLinearity(b *testing.B) {
	for _, push := range []time.Duration{50 * time.Millisecond, 100 * time.Millisecond, 200 * time.Millisecond} {
		for _, engines := range []int{100, 500, 1000, 2000} {
			name := fmt.Sprintf("N=%d/push=%dms", engines, push.Milliseconds())
			b.Run(name, func(b *testing.B) {
				var cpuCores, allocMBs, gcPerSec, maxSTWms, p99ms, maxMs, fds, goros, rxFPS, conflatedFPS float64
				for range b.N {
					ports, stopPubs := startEvalExternalPubs(b, engines, push)
					runtime.GC()
					time.Sleep(100 * time.Millisecond)
					baseGoros := runtime.NumGoroutine()
					baseFDs := evalOpenFDs()

					ctx, cancel := context.WithCancel(logr.NewContext(context.Background(), logr.Discard()))
					src := evalNewLocalSource(b, ctx, 5*time.Second)
					r := NewRuntime(50 * time.Millisecond)
					require.NoError(b, src.RegisterDependencies(r))
					require.NoError(b, r.Configure(&Config{}, logr.Discard()))

					eps := make([]fwkdl.Endpoint, engines)
					for i, port := range ports {
						eps[i] = r.NewEndpoint(ctx, &fwkdl.EndpointMetadata{
							ID:        k8stypes.NamespacedName{Namespace: "ns", Name: "pod-" + strconv.Itoa(i)},
							Address:   "127.0.0.1",
							Port:      "8000",
							RankIndex: port - 1,
						})
					}

					agesBuf := make([]time.Duration, engines)
					sampleAges := func() (time.Duration, time.Duration) {
						for i, ep := range eps {
							sn, ok := evalPeekSnap(ep, attrloadsnapshot.LoadSnapshotDataKey)
							if !ok || sn.ObservedAt.IsZero() {
								return time.Hour, time.Hour
							}
							agesBuf[i] = time.Since(sn.ObservedAt)
						}
						slices.Sort(agesBuf)
						return agesBuf[int(float64(engines-1)*0.99)], agesBuf[engines-1]
					}

					require.EventuallyWithT(b, func(c *assert.CollectT) {
						_, mx := sampleAges()
						assert.Less(c, mx, 2*time.Second)
					}, 30*time.Second, 30*time.Millisecond)
					time.Sleep(1 * time.Second)

					var ms0, ms1 runtime.MemStats
					runtime.ReadMemStats(&ms0)
					rx0, conf0 := evalReadLocalMetrics(attrloadsnapshot.LoadSnapshotSourceType)
					cpu0 := evalSelfCPUTime()
					wall0 := time.Now()
					time.Sleep(4 * time.Second)
					wallDur := time.Since(wall0)
					cpuDur := evalSelfCPUTime() - cpu0
					rx1, conf1 := evalReadLocalMetrics(attrloadsnapshot.LoadSnapshotSourceType)
					runtime.ReadMemStats(&ms1)

					rxFPS += (rx1 - rx0) / wallDur.Seconds()
					conflatedFPS += (conf1 - conf0) / wallDur.Seconds()
					fds += float64(evalOpenFDs() - baseFDs)
					goros += float64(runtime.NumGoroutine() - baseGoros)
					cpuCores += cpuDur.Seconds() / wallDur.Seconds()
					allocMBs += float64(ms1.TotalAlloc-ms0.TotalAlloc) / (1024 * 1024) / wallDur.Seconds()

					gcCount := ms1.NumGC - ms0.NumGC
					gcPerSec += float64(gcCount) / wallDur.Seconds()
					var maxSTW time.Duration
					for k := range min(int(gcCount), 256) {
						idx := (ms1.NumGC - 1 - uint32(k)) % 256
						maxSTW = max(maxSTW, time.Duration(ms1.PauseNs[idx]))
					}
					maxSTWms += float64(maxSTW.Microseconds()) / 1000.0

					var worstP99, worstMax time.Duration
					for end := time.Now().Add(2 * time.Second); time.Now().Before(end); time.Sleep(10 * time.Millisecond) {
						p99, mx := sampleAges()
						worstP99 = max(worstP99, p99)
						worstMax = max(worstMax, mx)
					}
					p99ms += float64(worstP99.Milliseconds())
					maxMs += float64(worstMax.Milliseconds())

					cancel()
					stopPubs()
					time.Sleep(200 * time.Millisecond)
				}
				n := float64(b.N)
				b.ReportMetric(rxFPS/n, "rx-frames/s")
				b.ReportMetric(conflatedFPS/n, "conflated/s")
				b.ReportMetric(fds/n, "fds")
				b.ReportMetric(goros/n, "goroutines")
				b.ReportMetric(cpuCores/n, "cpu-cores")
				b.ReportMetric(allocMBs/n, "alloc-MB/s")
				b.ReportMetric(gcPerSec/n, "gc/s")
				b.ReportMetric(maxSTWms/n, "max-stw-ms")
				b.ReportMetric(p99ms/n, "p99-age-ms")
				b.ReportMetric(maxMs/n, "max-age-ms")
				b.ReportMetric(0, "ns/op")
			})
		}
	}
}

// BenchmarkLoadSnapshotLocalVsSharded compares pure 4-EPP fleet CPU, allocation
// rate, goroutines (with mailbox parity), verified throughput, steady-state age,
// and crash failover (both uniform fallback showing thundering-herd peak conns
// and rank-staggered failover) across default-gob and compact-gob codecs.
func BenchmarkLoadSnapshotLocalVsSharded(b *testing.B) {
	const replicas, engines = 4, 100
	cases := []struct {
		name        string
		push        time.Duration
		sharded     bool
		sync        time.Duration
		protocol    string
		compactGob  bool
		staggerStep time.Duration
	}{
		{"50ms-local", 50 * time.Millisecond, false, 0, "", false, 0},
		{"50ms-sharded-v1-sync20ms-gob", 50 * time.Millisecond, true, 20 * time.Millisecond, "v1", false, 0},
		{"50ms-sharded-v2-sync20ms-gob-uniform", 50 * time.Millisecond, true, 20 * time.Millisecond, "v2", false, 0},
		{"50ms-sharded-v2-sync20ms-gob-staggered", 50 * time.Millisecond, true, 20 * time.Millisecond, "v2", false, 150 * time.Millisecond},
		{"50ms-sharded-v2-sync20ms-compactgob-staggered", 50 * time.Millisecond, true, 20 * time.Millisecond, "v2", true, 150 * time.Millisecond},
		{"100ms-local", 100 * time.Millisecond, false, 0, "", false, 0},
		{"100ms-sharded-v2-sync20ms-gob-staggered", 100 * time.Millisecond, true, 20 * time.Millisecond, "v2", false, 150 * time.Millisecond},
		{"100ms-sharded-v2-sync20ms-compactgob-staggered", 100 * time.Millisecond, true, 20 * time.Millisecond, "v2", true, 150 * time.Millisecond},
		{"200ms-local", 200 * time.Millisecond, false, 0, "", false, 0},
		{"200ms-sharded-v2-sync50ms-gob-staggered", 200 * time.Millisecond, true, 50 * time.Millisecond, "v2", false, 350 * time.Millisecond},
		{"200ms-sharded-v2-sync50ms-compactgob-staggered", 200 * time.Millisecond, true, 50 * time.Millisecond, "v2", true, 350 * time.Millisecond},
	}
	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			var conns, peakCrashConns, goros, cpuCores, allocMBs, ageMs, crashMs, rxRate float64
			for range b.N {
				runtime.GC()
				time.Sleep(100 * time.Millisecond)
				baseGoros := runtime.NumGoroutine()
				f := newEvalFleet(b, replicas, engines, tc.push, tc.sync, tc.sharded, tc.protocol, tc.compactGob, tc.staggerStep)
				time.Sleep(1 * time.Second)

				var ms0, ms1 runtime.MemStats
				runtime.ReadMemStats(&ms0)
				rx0 := f.totalReceivedFrames()
				cpu0 := evalSelfCPUTime()
				wall0 := time.Now()
				time.Sleep(4 * time.Second)
				wallDur := time.Since(wall0)
				cpuDur := evalSelfCPUTime() - cpu0
				rx1 := f.totalReceivedFrames()
				runtime.ReadMemStats(&ms1)

				conns += float64(f.activeConns())
				goros += float64(runtime.NumGoroutine() - baseGoros)
				cpuCores += cpuDur.Seconds() / wallDur.Seconds()
				allocMBs += float64(ms1.TotalAlloc-ms0.TotalAlloc) / (1024 * 1024) / wallDur.Seconds()
				rxRate += (rx1 - rx0) / wallDur.Seconds() / float64(replicas*engines)

				var worstSteady time.Duration
				for end := time.Now().Add(2 * time.Second); time.Now().Before(end); time.Sleep(5 * time.Millisecond) {
					worstSteady = max(worstSteady, f.oldest(1))
				}
				ageMs += float64(worstSteady.Milliseconds())

				f.resetPeakConns()
				f.cancels[0]()
				var worstCrash time.Duration
				for end := time.Now().Add(2500 * time.Millisecond); time.Now().Before(end); time.Sleep(5 * time.Millisecond) {
					worstCrash = max(worstCrash, f.oldest(1))
				}
				crashMs += float64(worstCrash.Milliseconds())
				if tc.sharded {
					peakCrashConns += float64(f.peakFleetConns.Load())
				} else {
					peakCrashConns += float64((replicas - 1) * engines)
				}

				f.close()
				time.Sleep(200 * time.Millisecond)
			}
			n := float64(b.N)
			b.ReportMetric(conns/n, "zmq-conns")
			b.ReportMetric(peakCrashConns/n, "peak-crash-conns")
			b.ReportMetric(goros/n, "goroutines")
			b.ReportMetric(rxRate/n, "rx-hz/replica/eng")
			b.ReportMetric(cpuCores/n, "cpu-cores")
			b.ReportMetric(allocMBs/n, "alloc-MB/s")
			b.ReportMetric(ageMs/n, "ms-oldest")
			b.ReportMetric(crashMs/n, "ms-oldest-after-crash")
			b.ReportMetric(0, "ns/op")
		})
	}
}

// BenchmarkLoadSnapshotShardedParity6110 mirrors PR #6110's BenchmarkShardedScraping
// (4 replicas, 100 engines, 50ms cadence, GOMAXPROCS=2, -benchtime=1x -count=5).
func BenchmarkLoadSnapshotShardedParity6110(b *testing.B) {
	const replicas, engines = 4, 100
	const pushInterval = 50 * time.Millisecond
	cases := []struct {
		name         string
		sharded      bool
		syncInterval time.Duration
		protocol     string
		staggerStep  time.Duration
	}{
		{"local-only", false, 200 * time.Millisecond, "v1", 0},
		{"sharded-v1-sync=200ms-uniform", true, 200 * time.Millisecond, "v1", 0},
		{"sharded-v1-sync=20ms-uniform", true, 20 * time.Millisecond, "v1", 0},
		{"sharded-v2-sync=20ms-uniform", true, 20 * time.Millisecond, "v2", 0},
		{"sharded-v2-sync=20ms-staggered", true, 20 * time.Millisecond, "v2", 150 * time.Millisecond},
	}
	for _, bc := range cases {
		b.Run(bc.name, func(b *testing.B) {
			var conns, peakCrash, decRate, age, takeover float64
			for range b.N {
				f := newEvalFleet(b, replicas, engines, pushInterval, bc.syncInterval, bc.sharded, bc.protocol, false, bc.staggerStep)
				time.Sleep(2 * time.Second)
				conns += float64(f.activeConns())

				dec0, start := f.ownerDecodes(), time.Now()
				time.Sleep(5 * time.Second)
				decRate += (f.ownerDecodes() - dec0) / time.Since(start).Seconds()

				worst := func(d time.Duration, first int) (oldest time.Duration) {
					for end := time.Now().Add(d); time.Now().Before(end); time.Sleep(5 * time.Millisecond) {
						oldest = max(oldest, f.oldest(first))
					}
					return oldest
				}
				age += float64(worst(5*time.Second, 1).Milliseconds())
				f.resetPeakConns()
				f.cancels[0]()
				takeover += float64(worst(3*time.Second, 1).Milliseconds())
				if bc.sharded {
					peakCrash += float64(f.peakFleetConns.Load())
				} else {
					peakCrash += float64((replicas - 1) * engines)
				}
				f.close()
				time.Sleep(200 * time.Millisecond)
			}
			n := float64(b.N)
			b.ReportMetric(conns/n, "zmq-conns")
			b.ReportMetric(peakCrash/n, "peak-crash-conns")
			b.ReportMetric(decRate/n/engines, "decodes/s/engine")
			b.ReportMetric(age/n, "ms-oldest")
			b.ReportMetric(takeover/n, "ms-oldest-after-crash")
			b.ReportMetric(0, "ns/op")
		})
	}
}

// BenchmarkLoadSnapshotEngineFanout measures pure ZMQ PUB TCP fan-out marginal
// CPU cost on an 8-DP-rank engine pod across R=1..32 EPP subscribers isolated
// in a child process (Go zmq4 over loopback; measures marginal transport fan-out
// for R-1 extra subscribers, not full GPU engine scheduler CPU).
func BenchmarkLoadSnapshotEngineFanout(b *testing.B) {
	const dpRanks = 8
	for _, push := range []time.Duration{50 * time.Millisecond, 100 * time.Millisecond} {
		for _, replicas := range []int{1, 2, 4, 8, 16, 32} {
			name := fmt.Sprintf("8DP/R=%d/push=%dms", replicas, push.Milliseconds())
			b.Run(name, func(b *testing.B) {
				var podCPU, maxSendMs float64
				for range b.N {
					ports := make([]int, dpRanks)
					lns := make([]net.Listener, dpRanks)
					for i := range dpRanks {
						ln, err := net.Listen("tcp", "127.0.0.1:0")
						require.NoError(b, err)
						lns[i] = ln
						ports[i] = ln.Addr().(*net.TCPAddr).Port
					}
					for _, ln := range lns {
						_ = ln.Close()
					}

					ctx, cancel := context.WithCancel(context.Background())
					var maxSendUs atomic.Int64
					var wg sync.WaitGroup
					topicBytes := []byte("load")
					for i, port := range ports {
						pub := zmq4.NewPub(ctx)
						require.NoError(b, pub.Listen(fmt.Sprintf("tcp://127.0.0.1:%d", port)))
						body := evalPreEncodedLoadStat(int64(i))
						wg.Add(1)
						go func(sock zmq4.Socket, payload []byte) {
							defer wg.Done()
							defer func() { _ = sock.Close() }()
							ticker := time.NewTicker(push)
							defer ticker.Stop()
							var seq uint64
							var seqBuf [8]byte
							for {
								select {
								case <-ctx.Done():
									return
								case <-ticker.C:
									seq++
									binary.BigEndian.PutUint64(seqBuf[:], seq)
									t0 := time.Now()
									_ = sock.Send(zmq4.NewMsgFrom(topicBytes, seqBuf[:], payload))
									us := time.Since(t0).Microseconds()
									for {
										cur := maxSendUs.Load()
										if us <= cur || maxSendUs.CompareAndSwap(cur, us) {
											break
										}
									}
								}
							}
						}(pub, body)
					}

					stopSubs := startEvalExternalSubs(b, replicas, ports)
					time.Sleep(800 * time.Millisecond)
					maxSendUs.Store(0)
					cpu0 := evalSelfCPUTime()
					wall0 := time.Now()
					time.Sleep(3 * time.Second)
					wallDur := time.Since(wall0)
					cpuDur := evalSelfCPUTime() - cpu0

					podCPU += cpuDur.Seconds() / wallDur.Seconds()
					maxSendMs += float64(maxSendUs.Load()) / 1000.0

					stopSubs()
					cancel()
					wg.Wait()
					time.Sleep(150 * time.Millisecond)
				}
				n := float64(b.N)
				b.ReportMetric(float64(dpRanks*replicas), "pod-conns")
				b.ReportMetric(podCPU/n, "pod-cpu-cores")
				b.ReportMetric(podCPU/n/dpRanks, "rank-cpu-cores")
				b.ReportMetric(maxSendMs/n, "max-send-ms")
				b.ReportMetric(0, "ns/op")
			})
		}
	}
}

// --- Experiment 6: vLLM ORCA in-band response-header per-replica sharing ---
//
// Models orca-load-source (request-driven in-band HTTP response headers carrying
// RunningReqs, WaitingReqs, and KVCacheUsage with zero persistent connections):
// each response lands on the single EPP replica that routed that request, so
// cross-replica sharing uses OwnershipPerReplica (every replica publishes its
// latest locally observed response and Aggregate picks the newest observation).

type evalORCAEndpoint struct {
	id        string
	endpoint  fwkdl.Endpoint
	latest    atomic.Pointer[attrloadsnapshot.LoadSnapshot]
	published atomic.Pointer[fwkdl.Cloneable]
	retired   atomic.Bool
	receiptMu sync.Mutex
	receipts  map[string]evalSnapReceipt
}

type evalORCALoadSource struct {
	typedName           fwkplugin.TypedName
	publisherID         string
	selfID              string
	pubSeq              atomic.Uint64
	loadSnapshotDataKey fwkplugin.DataKey
	slot                *fwkdl.Slot[*fwkdl.DynamicAttribute]
	ttl                 time.Duration
	shared              bool
	compactGob          bool
	emptyVal            fwkdl.Cloneable
	localResponses      atomic.Int64
	imports             atomic.Int64

	mu  sync.RWMutex
	eps map[string]*evalORCAEndpoint
}

var (
	_ fwkdl.EndpointExtractor       = (*evalORCALoadSource)(nil)
	_ fwkdl.Registrant              = (*evalORCALoadSource)(nil)
	_ fwkdl.CrossReplicaContributor = (*evalORCALoadSource)(nil)
	_ fwkdl.CrossReplicaImporter    = (*evalORCALoadSource)(nil)
)

const evalORCAFieldMask = attrloadsnapshot.FieldRunningReqs |
	attrloadsnapshot.FieldWaitingReqs |
	attrloadsnapshot.FieldKVCacheUsage

func newEvalORCALoadSource(selfID string, ttl time.Duration, shared, compactGob bool) *evalORCALoadSource {
	dk := attrloadsnapshot.LoadSnapshotDataKey
	var emptyVal fwkdl.Cloneable
	if compactGob {
		emptyVal = &evalCompactReplicatedSnapshot{}
	} else {
		emptyVal = &evalReplicatedSnapshot{}
	}
	return &evalORCALoadSource{
		typedName:           fwkplugin.TypedName{Type: "orca-load-source", Name: "orca-load-source"},
		publisherID:         uuid.NewString(),
		selfID:              selfID,
		loadSnapshotDataKey: dk,
		slot:                fwkdl.NewSlot[*fwkdl.DynamicAttribute](dk),
		ttl:                 ttl,
		shared:              shared,
		compactGob:          compactGob,
		emptyVal:            emptyVal,
		eps:                 make(map[string]*evalORCAEndpoint),
	}
}

func (s *evalORCALoadSource) TypedName() fwkplugin.TypedName { return s.typedName }

func (s *evalORCALoadSource) RegisterDependencies(r fwkdl.Registrar) error {
	return r.Register(fwkdl.PendingRegistration{
		Owner:      s.typedName,
		SourceType: sourcenotifications.EndpointNotificationSourceType,
		Extractor:  s,
		DefaultSource: sourcenotifications.NewEndpointDataSource(
			sourcenotifications.EndpointNotificationSourceType,
			sourcenotifications.EndpointNotificationSourceType,
		),
	})
}

func (s *evalORCALoadSource) Extract(_ context.Context, ev fwkdl.EndpointEvent) error {
	if ev.Endpoint == nil || ev.Endpoint.GetMetadata() == nil {
		return nil
	}
	id := ev.Endpoint.GetMetadata().GetID().String()
	switch ev.Type {
	case fwkdl.EventAddOrUpdate:
		s.mu.Lock()
		entry, exists := s.eps[id]
		if !exists || entry.endpoint != ev.Endpoint {
			if exists {
				entry.retired.Store(true)
			}
			entry = &evalORCAEndpoint{
				id:       id,
				endpoint: ev.Endpoint,
				receipts: make(map[string]evalSnapReceipt),
			}
			s.eps[id] = entry
		}
		s.slot.Put(ev.Endpoint.GetAttributes(), &fwkdl.DynamicAttribute{
			Get: func() fwkdl.Cloneable {
				if entry.retired.Load() {
					return nil
				}
				if sn := entry.latest.Load(); sn != nil {
					return sn
				}
				return nil
			},
		})
		s.mu.Unlock()
	case fwkdl.EventDelete:
		s.mu.Lock()
		if cur, ok := s.eps[id]; ok && cur.endpoint == ev.Endpoint {
			delete(s.eps, id)
			cur.retired.Store(true)
		}
		s.mu.Unlock()
	}
	return nil
}

// recordResponse simulates ResponseHeader parsing an ORCA endpoint-load-metrics
// header on the single EPP replica that routed a request to endpointID.
func (s *evalORCALoadSource) recordResponse(endpointID string, engSeq uint64, running, waiting int64, kv float64) {
	s.mu.RLock()
	entry := s.eps[endpointID]
	s.mu.RUnlock()
	if entry == nil || entry.retired.Load() {
		return
	}
	now := time.Now()
	snap := &attrloadsnapshot.LoadSnapshot{
		ObservedAt:   now,
		StalenessTTL: s.ttl,
		Sequence:     engSeq,
		Present:      evalORCAFieldMask,
		RunningReqs:  running,
		WaitingReqs:  waiting,
		KVCacheUsage: kv,
	}
	s.localResponses.Add(1)
	for {
		cur := entry.latest.Load()
		if cur != nil && cur.Sequence >= engSeq {
			break
		}
		if entry.latest.CompareAndSwap(cur, snap) {
			break
		}
	}
	if !s.shared {
		return
	}
	var pubVal fwkdl.Cloneable
	if s.compactGob {
		pubVal = &evalCompactReplicatedSnapshot{
			publisher: s.publisherID,
			replica:   s.selfID,
			endpoint:  endpointID,
			sequence:  s.pubSeq.Add(1),
			snapshot:  *snap,
			observed:  now,
		}
	} else {
		pubVal = &evalReplicatedSnapshot{
			Publisher: s.publisherID,
			Replica:   s.selfID,
			Endpoint:  endpointID,
			Sequence:  s.pubSeq.Add(1),
			Snapshot:  *snap,
			observed:  now,
		}
	}
	entry.published.Store(&pubVal)
}

func (s *evalORCALoadSource) CrossReplicaState() fwkdl.CrossReplicaSpec {
	return fwkdl.CrossReplicaSpec{
		StateKey:     fwkdl.StateKey("orcaload:" + s.typedName.Name),
		Ownership:    fwkdl.OwnershipPerReplica,
		Read:         s.readForSync,
		Aggregate:    s.aggregate,
		SyncDisabled: !s.shared,
	}
}

func (s *evalORCALoadSource) readForSync(endpointID string) fwkdl.Cloneable {
	s.mu.RLock()
	entry := s.eps[endpointID]
	s.mu.RUnlock()
	if entry == nil || entry.retired.Load() {
		return s.emptyVal
	}
	if p := entry.published.Load(); p != nil {
		return *p
	}
	return s.emptyVal
}

func (s *evalORCALoadSource) recordPeerReceipt(endpointID, publisher, replica string, seq uint64, age time.Duration, now time.Time) (time.Time, bool) {
	s.mu.RLock()
	entry := s.eps[endpointID]
	s.mu.RUnlock()
	if entry == nil {
		return time.Time{}, false
	}
	entry.receiptMu.Lock()
	defer entry.receiptMu.Unlock()
	if r, exists := entry.receipts[publisher]; exists && seq <= r.sequence {
		return r.observed, seq == r.sequence
	}
	obs := now.Add(-max(age, 0))
	entry.receipts[publisher] = evalSnapReceipt{
		replica:  replica,
		sequence: seq,
		observed: obs,
	}
	return obs, true
}

func (s *evalORCALoadSource) aggregate(values []any) any {
	now := time.Now()
	if s.compactGob {
		best := &evalCompactReplicatedSnapshot{}
		for _, v := range values {
			in, ok := v.(*evalCompactReplicatedSnapshot)
			if !ok || in == nil || in.sequence == 0 {
				continue
			}
			obs := in.observed
			if in.publisher != s.publisherID {
				var keep bool
				obs, keep = s.recordPeerReceipt(in.endpoint, in.publisher, in.replica, in.sequence, in.age, now)
				if !keep {
					continue
				}
			}
			if best.sequence == 0 || obs.After(best.observed) {
				best = in.observedAt(obs)
			}
		}
		return best
	}

	best := &evalReplicatedSnapshot{}
	for _, v := range values {
		in, ok := v.(*evalReplicatedSnapshot)
		if !ok || in == nil || in.Sequence == 0 {
			continue
		}
		obs := in.observed
		if in.Publisher != s.publisherID {
			var keep bool
			obs, keep = s.recordPeerReceipt(in.Endpoint, in.Publisher, in.Replica, in.Sequence, in.Age, now)
			if !keep {
				continue
			}
		}
		if best.Sequence == 0 || obs.After(best.observed) {
			best = in.observedAt(obs)
		}
	}
	return best
}

func (s *evalORCALoadSource) ImportCrossReplica(_ context.Context, endpointID string, peer any) error {
	var (
		seq      uint64
		observed time.Time
		sn       attrloadsnapshot.LoadSnapshot
	)
	switch in := peer.(type) {
	case *evalReplicatedSnapshot:
		if in == nil || in.Sequence == 0 {
			return nil
		}
		seq, observed, sn = in.Sequence, in.observed, in.Snapshot
	case *evalCompactReplicatedSnapshot:
		if in == nil || in.sequence == 0 {
			return nil
		}
		seq, observed, sn = in.sequence, in.observed, in.snapshot
	default:
		return fmt.Errorf("unexpected ORCA peer snapshot type %T", peer)
	}
	if seq == 0 {
		return nil
	}
	s.mu.RLock()
	entry := s.eps[endpointID]
	s.mu.RUnlock()
	if entry == nil {
		return errEvalSnapNotReady
	}
	if entry.retired.Load() {
		return nil
	}
	sn.ObservedAt = observed
	sn.StalenessTTL = s.ttl
	for {
		cur := entry.latest.Load()
		if cur != nil && cur.Sequence >= sn.Sequence {
			break
		}
		if entry.latest.CompareAndSwap(cur, &sn) {
			s.imports.Add(1)
			break
		}
	}
	return nil
}

type evalORCAFleet struct {
	endpoints [][]fwkdl.Endpoint
	sources   []*evalORCALoadSource
	cancels   []context.CancelFunc
	ids       []string
	replicas  int
	engines   int
}

func newEvalORCAFleet(tb testing.TB, replicas, engines int, syncInterval time.Duration, shared, compactGob bool) *evalORCAFleet {
	tb.Helper()
	peers := evalLocalReplicas(tb, replicas)
	f := &evalORCAFleet{
		endpoints: make([][]fwkdl.Endpoint, replicas),
		sources:   make([]*evalORCALoadSource, replicas),
		cancels:   make([]context.CancelFunc, replicas),
		ids:       make([]string, engines),
		replicas:  replicas,
		engines:   engines,
	}
	for eIdx := range engines {
		f.ids[eIdx] = "ns/pod-" + strconv.Itoa(eIdx)
	}

	for i, self := range peers {
		ctx, cancel := context.WithCancel(logr.NewContext(context.Background(), logr.Discard()))
		f.cancels[i] = cancel
		handle := fwkplugin.NewEppHandle(ctx, nil)
		r := NewRuntime(50 * time.Millisecond)
		src := newEvalORCALoadSource(self.ID.String(), 5*time.Second, shared, compactGob)
		f.sources[i] = src
		require.NoError(tb, src.RegisterDependencies(r))

		if shared {
			ps := evalIdentifiedPeers{peers: slices.Delete(slices.Clone(peers), i, i+1), self: self.ID}
			syncerParams := fmt.Sprintf(`{"port": %q, "protocolVersion": "v2", "stateTTL": "5s"}`, self.Port)
			sp, err := p2p.P2PSyncerFactory("p2p", json.NewDecoder(strings.NewReader(syncerParams)), handle)
			require.NoError(tb, err)
			syncer := sp.(*p2p.P2PSyncer)
			syncer.SetPeerSource(ps)
			require.NoError(tb, r.Configure(&Config{Syncer: syncer, SyncInterval: syncInterval}, logr.Discard()))
			require.NoError(tb, r.StartCrossReplicaSync(ctx))
		} else {
			require.NoError(tb, r.Configure(&Config{}, logr.Discard()))
		}

		for eIdx := range engines {
			ep := r.NewEndpoint(ctx, &fwkdl.EndpointMetadata{
				ID:      k8stypes.NamespacedName{Namespace: "ns", Name: "pod-" + strconv.Itoa(eIdx)},
				Address: "127.0.0.1",
				Port:    "8000",
			})
			require.NotNil(tb, ep)
			f.endpoints[i] = append(f.endpoints[i], ep)
		}
	}
	return f
}

func (f *evalORCAFleet) close() {
	for _, c := range f.cancels {
		c()
	}
}

func (f *evalORCAFleet) totalUpdates() int64 {
	var total int64
	for _, src := range f.sources {
		total += src.localResponses.Load() + src.imports.Load()
	}
	return total
}

// TestORCALoadSnapshotPerReplicaSharing verifies under -race that with
// OwnershipPerReplica, idle EPP replicas that never routed a request to an
// engine receive fresh ORCA LoadSnapshots from peers handling traffic, and
// converge to whichever replica observed the most recent response.
func TestORCALoadSnapshotPerReplicaSharing(t *testing.T) {
	for _, tc := range []struct {
		name       string
		compactGob bool
	}{
		{"default-gob", false},
		{"compact-gob", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := newEvalORCAFleet(t, 4, 4, 20*time.Millisecond, true, tc.compactGob)
			defer f.close()

			// Only replica 0 handles a request for pod-0; idle replicas 1..3 must receive it.
			f.sources[0].recordResponse("ns/pod-0", 1, 7, 3, 0.42)
			require.EventuallyWithT(t, func(c *assert.CollectT) {
				for r := range 4 {
					sn, ok := evalPeekSnap(f.endpoints[r][0], attrloadsnapshot.LoadSnapshotDataKey)
					if !assert.True(c, ok, "replica %d missing snapshot", r) {
						return
					}
					assert.Equal(c, uint64(1), sn.Sequence)
					assert.Equal(c, int64(7), sn.RunningReqs)
					assert.Equal(c, int64(3), sn.WaitingReqs)
					assert.InDelta(c, 0.42, sn.KVCacheUsage, 1e-6)
					assert.Equal(c, evalORCAFieldMask, sn.Present)
				}
			}, 3*time.Second, 10*time.Millisecond)

			// Later, replica 2 handles a newer request for pod-0; replicas 0, 1, 3 must advance.
			time.Sleep(25 * time.Millisecond)
			f.sources[2].recordResponse("ns/pod-0", 2, 12, 5, 0.78)
			require.EventuallyWithT(t, func(c *assert.CollectT) {
				for r := range 4 {
					sn, ok := evalPeekSnap(f.endpoints[r][0], attrloadsnapshot.LoadSnapshotDataKey)
					if !assert.True(c, ok, "replica %d missing updated snapshot", r) {
						return
					}
					assert.Equal(c, uint64(2), sn.Sequence)
					assert.Equal(c, int64(12), sn.RunningReqs)
					assert.Equal(c, int64(5), sn.WaitingReqs)
					assert.InDelta(c, 0.78, sn.KVCacheUsage, 1e-6)
				}
			}, 3*time.Second, 10*time.Millisecond)
		})
	}
}

// BenchmarkLoadSnapshotORCASharing compares local-only vs OwnershipPerReplica
// cross-replica sharing for in-band ORCA response headers (R=4, N=100, zero
// ZMQ sockets). Each engine completes one response per responseInterval and
// delivers the ORCA header to one EPP replica (round-robin, conservative best
// case for local-only), measuring freshness (P99/oldest age), 4-EPP CPU, heap
// allocations, and effective per-replica update rate.
func BenchmarkLoadSnapshotORCASharing(b *testing.B) {
	const replicas, engines = 4, 100
	cases := []struct {
		name             string
		responseInterval time.Duration
		shared           bool
		syncInterval     time.Duration
		compactGob       bool
	}{
		{"250ms-local-only", 250 * time.Millisecond, false, 0, false},
		{"250ms-shared-v2-sync20ms-gob", 250 * time.Millisecond, true, 20 * time.Millisecond, false},
		{"250ms-shared-v2-sync20ms-compactgob", 250 * time.Millisecond, true, 20 * time.Millisecond, true},
		{"50ms-local-only", 50 * time.Millisecond, false, 0, false},
		{"50ms-shared-v2-sync20ms-gob", 50 * time.Millisecond, true, 20 * time.Millisecond, false},
		{"50ms-shared-v2-sync20ms-compactgob", 50 * time.Millisecond, true, 20 * time.Millisecond, true},
	}

	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			var cpuCores, allocMBs, p99Ms, oldestMs, rxRate float64
			for range b.N {
				runtime.GC()
				time.Sleep(100 * time.Millisecond)
				f := newEvalORCAFleet(b, replicas, engines, tc.syncInterval, tc.shared, tc.compactGob)

				driverCtx, stopDriver := context.WithCancel(context.Background())
				var driverWG sync.WaitGroup
				driverWG.Add(1)
				go func() {
					defer driverWG.Done()
					// Spread 100 engines across 10 sub-buckets per responseInterval so
					// traffic arrivals are smooth rather than synchronized bursts.
					const buckets = 10
					subTick := max(time.Millisecond, tc.responseInterval/buckets)
					ticker := time.NewTicker(subTick)
					defer ticker.Stop()
					var seqs [engines]uint64
					bucket := 0
					for {
						select {
						case <-driverCtx.Done():
							return
						case <-ticker.C:
							for eIdx := bucket; eIdx < engines; eIdx += buckets {
								seqs[eIdx]++
								seq := seqs[eIdx]
								targetReplica := int((uint64(eIdx) + seq) % replicas)
								f.sources[targetReplica].recordResponse(
									f.ids[eIdx],
									seq,
									int64(4+seq%8),
									int64(seq%4),
									0.25+0.01*float64(seq%50),
								)
							}
							bucket = (bucket + 1) % buckets
						}
					}
				}()

				// Warm up long enough for every replica to observe every engine locally
				// (even in local-only mode, which takes replicas * responseInterval).
				warmup := max(1500*time.Millisecond, time.Duration(replicas+2)*tc.responseInterval)
				time.Sleep(warmup)

				var ms0, ms1 runtime.MemStats
				runtime.ReadMemStats(&ms0)
				u0 := f.totalUpdates()
				cpu0 := evalSelfCPUTime()
				wall0 := time.Now()
				time.Sleep(4 * time.Second)
				wallDur := time.Since(wall0)
				cpuDur := evalSelfCPUTime() - cpu0
				u1 := f.totalUpdates()
				runtime.ReadMemStats(&ms1)

				cpuCores += cpuDur.Seconds() / wallDur.Seconds()
				allocMBs += float64(ms1.TotalAlloc-ms0.TotalAlloc) / (1024 * 1024) / wallDur.Seconds()
				rxRate += float64(u1-u0) / wallDur.Seconds() / float64(replicas*engines)

				agesBuf := make([]time.Duration, replicas*engines)
				var worstP99, worstOldest time.Duration
				sampleDur := max(2*time.Second, time.Duration(replicas+1)*tc.responseInterval)
				for end := time.Now().Add(sampleDur); time.Now().Before(end); time.Sleep(10 * time.Millisecond) {
					k := 0
					for r := range replicas {
						for e := range engines {
							sn, ok := evalPeekSnap(f.endpoints[r][e], attrloadsnapshot.LoadSnapshotDataKey)
							if !ok || sn.ObservedAt.IsZero() {
								agesBuf[k] = time.Hour
							} else {
								agesBuf[k] = time.Since(sn.ObservedAt)
							}
							k++
						}
					}
					slices.Sort(agesBuf)
					p99 := agesBuf[int(float64(len(agesBuf)-1)*0.99)]
					oldest := agesBuf[len(agesBuf)-1]
					worstP99 = max(worstP99, p99)
					worstOldest = max(worstOldest, oldest)
				}
				p99Ms += float64(worstP99.Milliseconds())
				oldestMs += float64(worstOldest.Milliseconds())

				stopDriver()
				driverWG.Wait()
				f.close()
				time.Sleep(150 * time.Millisecond)
			}
			n := float64(b.N)
			b.ReportMetric(rxRate/n, "rx-hz/replica/eng")
			b.ReportMetric(cpuCores/n, "cpu-cores")
			b.ReportMetric(allocMBs/n, "alloc-MB/s")
			b.ReportMetric(p99Ms/n, "p99-age-ms")
			b.ReportMetric(oldestMs/n, "ms-oldest")
			b.ReportMetric(0, "ns/op")
		})
	}
}
