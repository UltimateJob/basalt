CXX ?= clang++
CXXFLAGS ?= -std=c++20 -O2 -Wall -Wextra -Iinclude

QWEN_ROOT ?= ../qwen4-local
STUDIO_PY := $(abspath $(QWEN_ROOT))/engines/mlx-venv/bin/python

BIN := build/basalt
SRC := src/main.cpp

.PHONY: all run studio clean

all: $(BIN)

$(BIN): $(SRC) include/basalt/version.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(SRC) -o $(BIN)

run: all
	./$(BIN)

studio:
	BASALT_MODEL_ROOT=$(abspath $(QWEN_ROOT)) $(STUDIO_PY) -m studio.app

clean:
	rm -rf build