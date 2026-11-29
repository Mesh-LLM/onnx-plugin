# ANE optimization experiments

Scope and baseline are in STATE.json. All timings are the native OCR pipeline, not inferencekit harness claims. Keep timings even for quality failures; record execution failures as NOT RUN with exact errors.

Sources checked 2026-11-29:
- https://onnxruntime.ai/docs/performance/model-optimizations/float16.html : reuse onnxconverter-common float16 conversion, keep external IO types; test exact native ORT version because supported operators differ.
- https://apple.github.io/coremltools/docs-guides/source/typed-execution.html : FP32 typed MLPrograms exclude ANE; FP16 bodies permit it. Existing NeuralNetwork baseline allows automatic FP16 but fragments the graph.
- https://apple.github.io/coremltools/docs-guides/source/flexible-inputs.html : enumerated fixed shapes improve compiler specialization, up to 128 shapes. Dynamic widths remain a likely limitation; verify actual graph support and placement.
- https://onnxruntime.ai/docs/tutorials/mobile/helpers/make-dynamic-shape-fixed.html : existing free-dimension/shape overrides before custom compilation.

Immediate queue:
1. Convert model bodies to FP16 with FP32 IO and use MLProgram. Falsifier: unsupported graph, quality differences, no partition reduction, or latency still above baseline.
2. Specialize shapes and group line requests of similar width. Falsifier: compiler cost/unused padded work outweighs dispatch reduction; preserve original valid-width masks.
3. Native Core ML/direct fused exports for neural portions, CPU decoding/layout. Only if ORT partitioning remains limiting. Compare whole-request timing and task output on the exact configuration.

Independent engine requirement: ORT CPU and ORT CoreML are one engine with different providers, not three engines. Native CoreML is a possible second runtime. No third widely used runtime for this exact OCR/ANE pipeline has been established; keep coverage incomplete rather than counting wrappers.
