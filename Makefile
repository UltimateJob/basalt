CXX ?= clang++
CXXFLAGS ?= -std=c++20 -O2 -Wall -Wextra -Iinclude

QWEN_ROOT ?= ../qwen4-local
STUDIO_PY := $(abspath $(QWEN_ROOT))/engines/mlx-venv/bin/python
MLX_DIR := $(abspath $(QWEN_ROOT))/engines/mlx-venv/lib/python3.12/site-packages/mlx

BIN := build/basalt
NATIVE := build/basalt-native
SRC := src/main.cpp
NATIVE_SRC := native/main.cpp

.PHONY: all native qwen4-bundle qwen4-layer qwen4-gdn qwen4-model bench-native bench-native-1.5b bench-context audit-qwen4 run studio clean

all: $(BIN)

$(BIN): $(SRC) include/basalt/version.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(SRC) -o $(BIN)

native: $(NATIVE)

$(NATIVE): $(NATIVE_SRC)
	@mkdir -p build
	$(CXX) -std=c++20 -O2 -Wall -Wextra -Iinclude -I$(MLX_DIR)/include \
		$(NATIVE_SRC) -L$(MLX_DIR)/lib -lmlx \
		-Wl,-rpath,$(MLX_DIR)/lib -o $(NATIVE)

run: all
	./$(BIN)

bench-native: native
	$(STUDIO_PY) bench/native_tps.py --model models/qwen2.5-0.5b-4bit \
		--native $(NATIVE) --runs 3 --max-tokens 128

bench-native-1.5b: native
	$(STUDIO_PY) bench/native_tps.py --model models/qwen2.5-1.5b-4bit \
		--native $(NATIVE) --runs 3 --max-tokens 128 \
		--out benchmarks/native_tps_1.5b.json

bench-context: native
	$(STUDIO_PY) bench/native_context.py --model models/qwen2.5-0.5b-4bit \
		--native $(NATIVE) --contexts 8192,16384,32768 --gen 64 --runs 2 \
		--out benchmarks/native_context.json

audit-qwen4:
	$(STUDIO_PY) tools/qwen4_audit.py \
		/Users/insightos/workspace/qwen4-local/models/mlx-4bit

qwen4-bundle:
	$(STUDIO_PY) tools/qwen4_layer_bundle.py --layer 3 --out tests/qwen4/layer3
	$(STUDIO_PY) tools/qwen4_layer_bundle.py --layer 3 --length 8 --out tests/qwen4/layer3_seq8
	$(STUDIO_PY) tools/qwen4_layer_bundle.py --layer 7 --length 8 --out tests/qwen4/layer7_seq8
	$(STUDIO_PY) tools/qwen4_layer_bundle.py --layer 0 --length 8 --out tests/qwen4/layer0_seq8
	$(STUDIO_PY) tools/qwen4_layer_bundle.py --layer 4 --length 8 --out tests/qwen4/layer4_seq8
	$(STUDIO_PY) tools/qwen4_layer_bundle.py --layer 1 --length 8 --quantized-ple --out tests/qwen4/layer1_seq8

qwen4-layer:
	$(CXX) -std=c++20 -O2 -Wall -Wextra -Iinclude -I$(MLX_DIR)/include \
		native/qwen4_layer.cpp -L$(MLX_DIR)/lib -lmlx \
		-Wl,-rpath,$(MLX_DIR)/lib -o build/qwen4-layer
	./build/qwen4-layer tests/qwen4/layer3
	./build/qwen4-layer tests/qwen4/layer3_seq8

qwen4-gdn:
	$(CXX) -std=c++20 -O2 -Wall -Wextra -Iinclude -I$(MLX_DIR)/include \
		native/qwen4_gdn_layer.cpp -L$(MLX_DIR)/lib -lmlx \
		-Wl,-rpath,$(MLX_DIR)/lib -o build/qwen4-gdn
	./build/qwen4-gdn tests/qwen4/layer0_seq8
	./build/qwen4-gdn tests/qwen4/layer4_seq8
	./build/qwen4-gdn tests/qwen4/layer1_seq8

qwen4-model:
	$(CXX) -std=c++20 -O2 -Wall -Wextra -Iinclude -I$(MLX_DIR)/include \
		native/qwen4_model.cpp -L$(MLX_DIR)/lib -lmlx \
		-Wl,-rpath,$(MLX_DIR)/lib -o build/qwen4-model
	./build/qwen4-model tests/qwen4/model_seq4 --gen 16

studio:
	BASALT_MODEL_ROOT=$(abspath $(QWEN_ROOT)) $(STUDIO_PY) -m studio.app

clean:
	rm -rf build