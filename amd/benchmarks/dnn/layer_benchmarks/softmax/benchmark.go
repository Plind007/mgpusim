package softmax

import (
	"log"
	"math"
	"math/rand"

	"github.com/sarchlab/mgpusim/v4/amd/arch"
	"github.com/sarchlab/mgpusim/v4/amd/benchmarks/dnn/gputensor"
	"github.com/sarchlab/mgpusim/v4/amd/benchmarks/dnn/tensor"
	"github.com/sarchlab/mgpusim/v4/amd/driver"
)

type Benchmark struct {
	driver           *driver.Driver
	context          *driver.Context
	gpus             []int
	useUnifiedMemory bool

	Arch arch.Type

	Batch   int
	Classes int

	operator *gputensor.GPUOperator
	Input    tensor.Tensor
	Output   tensor.Tensor
}

func NewBenchmark(driver *driver.Driver) *Benchmark {
	b := &Benchmark{driver: driver}
	b.context = b.driver.Init()
	b.operator = gputensor.NewGPUOperator(b.driver, b.context)
	b.operator.ReportTime()
	return b
}

func (b *Benchmark) EnableVerification() {
	b.operator.EnableVerification()
}

func (b *Benchmark) SelectGPU(gpus []int) {
	if len(gpus) > 1 {
		panic("Softmax benchmark can only run on a single GPU for now.")
	}
	b.gpus = gpus
}

func (b *Benchmark) SetUnifiedMemory() {
	b.useUnifiedMemory = true
}

func (b *Benchmark) Run() {
	b.operator.Arch = b.Arch
	b.driver.SelectGPU(b.context, b.gpus[0])
	b.initMem()
	b.exec()
}

func (b *Benchmark) initMem() {
	data := make([]float64, b.Batch*b.Classes)
	for i := range data {
		data[i] = rand.Float64()*2 - 1 // [-1, 1]
	}
	b.Input = b.operator.CreateWithData(data, []int{b.Batch, b.Classes}, "NC")
}

func (b *Benchmark) exec() {
	b.Output = b.operator.Softmax(b.Input)
}

func (b *Benchmark) Verify() {
	out := b.Output.Vector()
	eps := 1e-3

	for i := 0; i < b.Batch; i++ {
		sum := 0.0
		for j := 0; j < b.Classes; j++ {
			v := out[i*b.Classes+j]
			if v < 0 {
				log.Panicf("softmax output < 0 at (%d,%d): %f", i, j, v)
			}
			sum += v
		}
		if math.Abs(sum-1.0) > eps {
			log.Panicf("row %d sum mismatch, got %f", i, sum)
		}
	}
	log.Printf("Passed!\n")
}
