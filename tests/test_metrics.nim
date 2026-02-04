## Unit tests for metrics module
## Tests: Counter, Gauge, Histogram, MetricsRegistry, PipelineMetrics

import unittest
import std/[json, tables, math]
import ../src/runtime/metrics

suite "Counter":

  test "newCounter initializes to zero":
    var c = newCounter("test_counter")
    check c.get() == 0
    check c.name == "test_counter"

  test "Counter inc increments value":
    var c = newCounter("test")
    c.inc()
    check c.get() == 1
    c.inc(5)
    check c.get() == 6

  test "Counter with labels":
    let labels = {"method": "POST", "path": "/api"}.toTable
    var c = newCounter("requests", labels)
    check c.labels["method"] == "POST"
    check c.labels["path"] == "/api"

  test "Counter toJson":
    var c = newCounter("test")
    c.inc(42)
    let json = c.toJson()
    check json["name"].getStr() == "test"
    check json["type"].getStr() == "counter"
    check json["value"].getInt() == 42

suite "Gauge":

  test "newGauge initializes to zero":
    var g = newGauge("test_gauge")
    check g.get() == 0.0
    check g.name == "test_gauge"

  test "Gauge set":
    var g = newGauge("test")
    g.set(42.5)
    check g.get() == 42.5

  test "Gauge inc and dec":
    var g = newGauge("test")
    g.set(10.0)
    g.inc(5.0)
    check g.get() == 15.0
    g.dec(3.0)
    check g.get() == 12.0

  test "Gauge toJson":
    var g = newGauge("test")
    g.set(3.14)
    let json = g.toJson()
    check json["name"].getStr() == "test"
    check json["type"].getStr() == "gauge"
    check abs(json["value"].getFloat() - 3.14) < 0.01

suite "Histogram":

  test "newHistogram initializes correctly":
    var h = newHistogram("latency", @[10.0, 50.0, 100.0])
    check h.name == "latency"
    check h.count == 0
    check h.sum == 0.0
    check h.buckets.len == 3

  test "Histogram observe":
    var h = newHistogram("latency", @[10.0, 50.0, 100.0])
    h.observe(5.0)
    h.observe(25.0)
    h.observe(75.0)
    check h.count == 3
    check h.sum == 105.0

  test "Histogram mean":
    var h = newHistogram("test", @[100.0])
    h.observe(10.0)
    h.observe(20.0)
    h.observe(30.0)
    check abs(h.mean() - 20.0) < 0.01

  test "Histogram mean with no observations":
    var h = newHistogram("test", @[100.0])
    check h.mean() == 0.0

  test "Histogram bucket counting":
    var h = newHistogram("test", @[10.0, 50.0, 100.0])
    h.observe(5.0)   # bucket 0 (<=10)
    h.observe(15.0)  # bucket 1 (<=50)
    h.observe(75.0)  # bucket 2 (<=100)
    h.observe(200.0) # +Inf bucket
    check h.counts[0] == 1
    check h.counts[1] == 1
    check h.counts[2] == 1
    check h.counts[3] == 1  # +Inf

  test "Histogram toJson":
    var h = newHistogram("test", @[10.0, 50.0])
    h.observe(5.0)
    h.observe(25.0)
    let json = h.toJson()
    check json["name"].getStr() == "test"
    check json["type"].getStr() == "histogram"
    check json["count"].getInt() == 2
    check json["sum"].getFloat() == 30.0

suite "MetricsRegistry":

  test "newMetricsRegistry creates registry":
    let reg = newMetricsRegistry("node-test")
    check reg.nodeId == "node-test"
    check reg.counters.len == 0
    check reg.gauges.len == 0
    check reg.histograms.len == 0

  test "getOrCreateCounter creates counter":
    let reg = newMetricsRegistry("test")
    var c = reg.getOrCreateCounter("test_counter")
    c.inc()
    check c.get() == 1

  test "getOrCreateGauge creates gauge":
    let reg = newMetricsRegistry("test")
    var g = reg.getOrCreateGauge("test_gauge")
    g.set(42.0)
    check g.get() == 42.0

  test "getOrCreateHistogram creates histogram":
    let reg = newMetricsRegistry("test")
    var h = reg.getOrCreateHistogram("test_hist")
    h.observe(10.0)
    check h.count == 1

  test "registerStandardMetrics":
    let reg = newMetricsRegistry("test")
    reg.registerStandardMetrics()
    check reg.counters.len > 0
    check reg.gauges.len > 0
    check reg.histograms.len > 0

  test "MetricsRegistry toJson":
    let reg = newMetricsRegistry("test-node")
    discard reg.getOrCreateCounter("requests")
    discard reg.getOrCreateGauge("active")
    let json = reg.toJson()
    check json["nodeId"].getStr() == "test-node"
    check json.hasKey("uptime_seconds")
    check json.hasKey("counters")
    check json.hasKey("gauges")

suite "PipelineMetrics":

  test "newPipelineMetrics initializes to zero":
    let pm = newPipelineMetrics()
    check pm.tokensProcessed == 0
    check pm.tokensGenerated == 0
    check pm.totalLatencyMs == 0.0

  test "recordTokenProcessed":
    var pm = newPipelineMetrics()
    pm.recordTokenProcessed(100.0)
    pm.recordTokenProcessed(200.0)
    check pm.tokensProcessed == 2
    check pm.totalLatencyMs == 300.0

  test "recordTokenGenerated":
    var pm = newPipelineMetrics()
    pm.recordTokenGenerated()
    pm.recordTokenGenerated()
    check pm.tokensGenerated == 2

  test "recordLayerLatency":
    var pm = newPipelineMetrics()
    pm.recordLayerLatency(0, 10.0)
    pm.recordLayerLatency(1, 20.0)
    pm.recordLayerLatency(0, 5.0)
    check pm.layerLatencyMs.len >= 2
    check pm.layerLatencyMs[0] == 15.0
    check pm.layerLatencyMs[1] == 20.0

  test "recordNetworkLatency":
    var pm = newPipelineMetrics()
    pm.recordNetworkLatency(50.0)
    pm.recordNetworkLatency(25.0)
    check pm.networkLatencyMs == 75.0

  test "recordKVCacheHit and Miss":
    var pm = newPipelineMetrics()
    pm.recordKVCacheHit()
    pm.recordKVCacheHit()
    pm.recordKVCacheMiss()
    check pm.kvCacheHits == 2
    check pm.kvCacheMisses == 1

  test "recordSpeculativeResult":
    var pm = newPipelineMetrics()
    pm.recordSpeculativeResult(5, 2)
    check pm.speculativeAccepted == 5
    check pm.speculativeRejected == 2

  test "recordCheckpoint":
    var pm = newPipelineMetrics()
    pm.recordCheckpoint()
    pm.recordCheckpoint()
    check pm.checkpointsSaved == 2

  test "recordError":
    var pm = newPipelineMetrics()
    pm.recordError()
    check pm.errors == 1

  test "throughput calculation":
    var pm = newPipelineMetrics()
    pm.recordTokenProcessed(500.0)
    pm.recordTokenProcessed(500.0)
    # 2 tokens in 1000ms = 2 tokens/sec
    check abs(pm.throughput() - 2.0) < 0.01

  test "avgLatency calculation":
    var pm = newPipelineMetrics()
    pm.recordTokenProcessed(100.0)
    pm.recordTokenProcessed(200.0)
    # Avg of 100 and 200 = 150
    check abs(pm.avgLatency() - 150.0) < 0.01

  test "speculativeAcceptanceRate":
    var pm = newPipelineMetrics()
    pm.recordSpeculativeResult(7, 3)  # 70% acceptance
    check abs(pm.speculativeAcceptanceRate() - 0.7) < 0.01

  test "kvCacheHitRate":
    var pm = newPipelineMetrics()
    pm.recordKVCacheHit()
    pm.recordKVCacheHit()
    pm.recordKVCacheMiss()  # 2 hits, 1 miss = 66.67%
    check abs(pm.kvCacheHitRate() - 0.6667) < 0.01

  test "PipelineMetrics toJson":
    var pm = newPipelineMetrics()
    pm.recordTokenProcessed(100.0)
    pm.recordTokenGenerated()
    let json = pm.toJson()
    check json["tokensProcessed"].getInt() == 1
    check json["tokensGenerated"].getInt() == 1

suite "Constants":

  test "LATENCY_BUCKETS defined":
    check LATENCY_BUCKETS.len > 0
    check LATENCY_BUCKETS[0] < LATENCY_BUCKETS[^1]

  test "TOKENS_BUCKETS defined":
    check TOKENS_BUCKETS.len > 0

when isMainModule:
  echo "Running metrics tests..."
