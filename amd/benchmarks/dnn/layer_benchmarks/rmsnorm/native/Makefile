# Docker-based HIP compilation for rmsnorm
# Uses ROCm Docker image - no local ROCm installation required

DOCKER_IMAGE = rocm/dev-ubuntu-24.04:7.1.1
GPU_TARGET = gfx942
SRC = rmsnorm.cpp
GPU_OBJ = rmsnorm-hip-amdgcn-amd-amdhsa-$(GPU_TARGET).o
HSACO = rmsnorm.hsaco
DISASM = rmsnorm.disasm

# Run hipcc inside Docker container
# --platform linux/amd64 required for Apple Silicon Macs
DOCKER_RUN = docker run --rm --platform linux/amd64 -v $(PWD):/work -w /work $(DOCKER_IMAGE)

.PHONY: all clean clean-all regen-disasm

all: $(HSACO)

$(HSACO): $(SRC)
	$(DOCKER_RUN) hipcc --save-temps -c --offload-arch=$(GPU_TARGET) $<
	cp $(GPU_OBJ) $(HSACO)

regen-disasm: $(HSACO)
	$(DOCKER_RUN) /opt/rocm/llvm/bin/llvm-objdump --disassemble --mcpu=$(GPU_TARGET) $(HSACO) > $(DISASM)
	@echo "Updated $(DISASM)"

clean:
	rm -f *.ll *.bc *.s *.o *.cui *.fatbin *.hipfb
	@echo "Note: $(HSACO) and $(DISASM) are preserved (checked into git)"

clean-all: clean
	rm -f $(HSACO) $(DISASM)
