package main

import (
	"flag"
	"math/rand"

	"github.com/sarchlab/mgpusim/v4/amd/benchmarks/dnn/layer_benchmarks/softmax"
	"github.com/sarchlab/mgpusim/v4/amd/samples/runner"
)

var batch = flag.Int("batch", 32, "batch size")
var classes = flag.Int("classes", 1000, "number of classes")

func main() {
	rand.Seed(1)
	flag.Parse()

	r := new(runner.Runner).Init()

	b := softmax.NewBenchmark(r.Driver())
	b.Batch = *batch
	b.Classes = *classes
	b.Arch = r.ArchType

	r.AddBenchmark(b)
	r.Run()
}
