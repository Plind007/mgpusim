package main

import (
	"flag"

	"github.com/sarchlab/mgpusim/v4/amd/benchmarks/dnn/layer_benchmarks/rmsnorm"
	"github.com/sarchlab/mgpusim/v4/amd/samples/runner"
)

var rows = flag.Int("rows", 1024, "Number of rows (tokens).")
var cols = flag.Int("cols", 4096, "Number of columns (hidden size).")
var eps = flag.Float64("eps", 1e-5, "RMSNorm epsilon.")
var wg = flag.Uint("wg", 256, "Workgroup size, must be power-of-two and <= 256.")

func main() {
	flag.Parse()

	r := new(runner.Runner).Init()

	benchmark := rmsnorm.NewBenchmark(r.Driver())
	benchmark.Arch = r.ArchType
	benchmark.Rows = *rows
	benchmark.Cols = *cols
	benchmark.Eps = float32(*eps)
	benchmark.WorkgroupSize = uint16(*wg)

	r.AddBenchmark(benchmark)
	r.Run()
}
