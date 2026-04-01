// Package rmsnorm implements the RMSNorm benchmark.
package rmsnorm

import (
	"log"
	"math"
	"math/rand"

	// embed hsaco files
	_ "embed"

	"github.com/sarchlab/mgpusim/v4/amd/arch"
	"github.com/sarchlab/mgpusim/v4/amd/driver"
	"github.com/sarchlab/mgpusim/v4/amd/insts"
)

// GCN3 kernel arguments.
type gcn3KernelArgs struct {
	Input  driver.Ptr
	Gamma  driver.Ptr
	Output driver.Ptr
	Rows   int32
	Cols   int32
	Eps    float32
	Pad0   uint32

	HiddenGlobalOffsetX int64
	HiddenGlobalOffsetY int64
	HiddenGlobalOffsetZ int64
}

// cdna3HiddenArgs defines implicit kernel arguments required by CDNA3 (gfx942).
type cdna3HiddenArgs struct {
	HiddenBlockCountX   uint32
	HiddenBlockCountY   uint32
	HiddenBlockCountZ   uint32
	HiddenGroupSizeX    uint16
	HiddenGroupSizeY    uint16
	HiddenGroupSizeZ    uint16
	HiddenRemainderX    uint16
	HiddenRemainderY    uint16
	HiddenRemainderZ    uint16
	Pad                 [16]byte
	HiddenGlobalOffsetX int64
	HiddenGlobalOffsetY int64
	HiddenGlobalOffsetZ int64
	HiddenGridDims      uint16
}

// CDNA3 kernel arguments.
type cdna3KernelArgs struct {
	Input  driver.Ptr
	Gamma  driver.Ptr
	Output driver.Ptr
	Rows   int32
	Cols   int32
	Eps    float32
	Pad0   uint32
	cdna3HiddenArgs
}

// Benchmark defines the RMSNorm benchmark.
type Benchmark struct {
	driver  *driver.Driver
	context *driver.Context
	gpus    []int
	kernel  *insts.KernelCodeObject

	Arch          arch.Type
	Rows          int
	Cols          int
	Eps           float32
	WorkgroupSize uint16

	inputData  []float32
	gammaData  []float32
	outputData []float32

	gInput  driver.Ptr
	gGamma  driver.Ptr
	gOutput driver.Ptr

	useUnifiedMemory    bool
	verificationEnabled bool
}

//go:embed kernels.hsaco
var gcn3HSACOBytes []byte

//go:embed kernels_gfx942.hsaco
var cdna3HSACOBytes []byte

// NewBenchmark creates a new RMSNorm benchmark.
func NewBenchmark(driver *driver.Driver) *Benchmark {
	b := &Benchmark{
		driver:        driver,
		Rows:          1024,
		Cols:          4096,
		Eps:           1e-5,
		WorkgroupSize: 256,
	}

	b.context = driver.Init()

	return b
}

// EnableVerification enables CPU-GPU result verification.
func (b *Benchmark) EnableVerification() {
	b.verificationEnabled = true
}

// SelectGPU selects the GPU(s) used by the benchmark.
func (b *Benchmark) SelectGPU(gpus []int) {
	b.gpus = gpus
}

// SetUnifiedMemory enables unified memory allocation.
func (b *Benchmark) SetUnifiedMemory() {
	b.useUnifiedMemory = true
}

// Run executes the benchmark.
func (b *Benchmark) Run() {
	b.validateConfig()
	b.loadProgram()

	if len(b.gpus) == 0 {
		log.Panic("no GPU selected")
	}
	if len(b.gpus) > 1 {
		log.Panic("RMSNorm benchmark currently supports single GPU only")
	}

	b.driver.SelectGPU(b.context, b.gpus[0])

	b.initMem()
	b.exec()
}

func (b *Benchmark) validateConfig() {
	if b.Rows <= 0 || b.Cols <= 0 {
		log.Panicf("invalid shape rows=%d cols=%d", b.Rows, b.Cols)
	}

	if b.WorkgroupSize == 0 {
		b.WorkgroupSize = 256
	}

	if b.WorkgroupSize > 256 {
		log.Panic("workgroup size must be <= 256 for current kernel")
	}

	if !isPowerOfTwo(b.WorkgroupSize) {
		log.Panic("workgroup size must be a power of two")
	}
}

func isPowerOfTwo(v uint16) bool {
	return v != 0 && (v&(v-1)) == 0
}

func (b *Benchmark) loadProgram() {
	var hsacoBytes []byte

	if b.Arch == arch.CDNA3 {
		hsacoBytes = cdna3HSACOBytes
	} else {
		hsacoBytes = gcn3HSACOBytes
	}

	if len(hsacoBytes) == 0 {
		log.Panic("kernel hsaco is empty, please compile and place hsaco file")
	}

	b.kernel = insts.LoadKernelCodeObjectFromBytes(hsacoBytes, "RMSNormForward")
	if b.kernel == nil {
		log.Panic("failed to load RMSNormForward kernel binary")
	}
}

func (b *Benchmark) initMem() {
	numElem := b.Rows * b.Cols
	inputBytes := uint64(numElem * 4)
	gammaBytes := uint64(b.Cols * 4)
	outputBytes := uint64(numElem * 4)

	if b.useUnifiedMemory {
		b.gInput = b.driver.AllocateUnifiedMemory(b.context, inputBytes)
		b.gGamma = b.driver.AllocateUnifiedMemory(b.context, gammaBytes)
		b.gOutput = b.driver.AllocateUnifiedMemory(b.context, outputBytes)
	} else {
		b.gInput = b.driver.AllocateMemory(b.context, inputBytes)
		b.driver.Distribute(b.context, b.gInput, inputBytes, b.gpus)

		b.gGamma = b.driver.AllocateMemory(b.context, gammaBytes)
		b.driver.Distribute(b.context, b.gGamma, gammaBytes, b.gpus)

		b.gOutput = b.driver.AllocateMemory(b.context, outputBytes)
		b.driver.Distribute(b.context, b.gOutput, outputBytes, b.gpus)
	}

	b.inputData = make([]float32, numElem)
	b.gammaData = make([]float32, b.Cols)
	b.outputData = make([]float32, numElem)

	rng := rand.New(rand.NewSource(1))
	for i := 0; i < numElem; i++ {
		b.inputData[i] = float32(rng.Float64()*2.0 - 1.0)
	}
	for i := 0; i < b.Cols; i++ {
		b.gammaData[i] = float32(0.5 + rng.Float64())
	}

	b.driver.MemCopyH2D(b.context, b.gInput, b.inputData)
	b.driver.MemCopyH2D(b.context, b.gGamma, b.gammaData)
}

func (b *Benchmark) exec() {
	globalSize := [3]uint32{uint32(b.Rows) * uint32(b.WorkgroupSize), 1, 1}
	localSize := [3]uint16{b.WorkgroupSize, 1, 1}

	if b.Arch == arch.CDNA3 {
		args := cdna3KernelArgs{
			Input:           b.gInput,
			Gamma:           b.gGamma,
			Output:          b.gOutput,
			Rows:            int32(b.Rows),
			Cols:            int32(b.Cols),
			Eps:             b.Eps,
			cdna3HiddenArgs: newCDNA3HiddenArgs(globalSize, localSize),
		}
		b.driver.LaunchKernel(b.context, b.kernel, globalSize, localSize, &args)
	} else {
		args := gcn3KernelArgs{
			Input:               b.gInput,
			Gamma:               b.gGamma,
			Output:              b.gOutput,
			Rows:                int32(b.Rows),
			Cols:                int32(b.Cols),
			Eps:                 b.Eps,
			HiddenGlobalOffsetX: 0,
			HiddenGlobalOffsetY: 0,
			HiddenGlobalOffsetZ: 0,
		}
		b.driver.LaunchKernel(b.context, b.kernel, globalSize, localSize, &args)
	}

	b.driver.MemCopyD2H(b.context, b.outputData, b.gOutput)
}

// Verify verifies the result against CPU implementation.
func (b *Benchmark) Verify() {
	if !b.verificationEnabled {
		return
	}

	cpuOutput := b.cpuRMSNorm()

	for i := 0; i < len(cpuOutput); i++ {
		if !almostEqual(cpuOutput[i], b.outputData[i], 1e-4, 1e-3) {
			row := i / b.Cols
			col := i % b.Cols
			log.Panicf(
				"mismatch at row=%d col=%d, expected=%f, got=%f",
				row, col, cpuOutput[i], b.outputData[i],
			)
		}
	}

	log.Printf("Passed!\n")
}

func (b *Benchmark) cpuRMSNorm() []float32 {
	out := make([]float32, len(b.inputData))

	for r := 0; r < b.Rows; r++ {
		base := r * b.Cols

		var sumSq float64
		for c := 0; c < b.Cols; c++ {
			v := float64(b.inputData[base+c])
			sumSq += v * v
		}

		meanSq := sumSq / float64(b.Cols)
		invRMS := float32(1.0 / math.Sqrt(meanSq+float64(b.Eps)))

		for c := 0; c < b.Cols; c++ {
			out[base+c] = b.inputData[base+c] * invRMS * b.gammaData[c]
		}
	}

	return out
}

func almostEqual(a, b, absTol, relTol float32) bool {
	diff := float32(math.Abs(float64(a - b)))
	limit := absTol + relTol*float32(math.Abs(float64(a)))
	return diff <= limit
}

func newCDNA3HiddenArgs(
	globalSize [3]uint32,
	localSize [3]uint16,
) cdna3HiddenArgs {
	h := cdna3HiddenArgs{
		HiddenGroupSizeX: localSize[0],
		HiddenGroupSizeY: localSize[1],
		HiddenGroupSizeZ: localSize[2],
	}

	for i := 0; i < 3; i++ {
		g := globalSize[i]
		l := uint32(localSize[i])
		blockCount := (g + l - 1) / l
		remainder := g % l

		switch i {
		case 0:
			h.HiddenBlockCountX = blockCount
			h.HiddenRemainderX = uint16(remainder)
		case 1:
			h.HiddenBlockCountY = blockCount
			h.HiddenRemainderY = uint16(remainder)
		case 2:
			h.HiddenBlockCountZ = blockCount
			h.HiddenRemainderZ = uint16(remainder)
		}
	}

	h.HiddenGridDims = 1
	if globalSize[2] > 1 {
		h.HiddenGridDims = 3
	} else if globalSize[1] > 1 {
		h.HiddenGridDims = 2
	}

	return h
}
