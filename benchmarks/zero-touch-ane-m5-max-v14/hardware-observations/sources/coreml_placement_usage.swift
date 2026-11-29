// Evidence-only inspector. Preserve missing usage separately from an unknown
// future compute-device enum. Neither condition establishes CPU or ANE work.
import CoreML
import Foundation

@main
struct PlacementUsage {
    static func compiledModels(_ root: URL) -> [URL] {
        guard let enumerator = FileManager.default.enumerator(at: root, includingPropertiesForKeys: nil) else { return [] }
        var result: [URL] = []
        for case let url as URL in enumerator {
            if url.pathExtension == "mlmodelc" {
                result.append(url)
                enumerator.skipDescendants()
            }
        }
        return result.sorted { $0.path < $1.path }
    }

    static func device(_ value: MLComputeDevice) -> String {
        switch value {
        case .cpu: return "cpu"
        case .gpu: return "gpu"
        case .neuralEngine: return "ane"
        @unknown default: return "unknown_enum"
        }
    }

    static func main() async throws {
        let root = URL(fileURLWithPath: CommandLine.arguments[1])
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuAndNeuralEngine
        var models: [[String: Any]] = []
        for url in compiledModels(root) {
            let plan = try await MLComputePlan.load(contentsOf: url, configuration: configuration)
            var operations: [[String: Any]] = []
            switch plan.modelStructure {
            case .neuralNetwork(let network):
                for (index, layer) in network.layers.enumerated() {
                    let usage = plan.deviceUsage(for: layer)
                    operations.append([
                        "operation": layer.type,
                        "name": layer.name,
                        "structure_path": "layer/\(index)",
                        "usage_available": usage != nil,
                        "preferred_device": usage.map { device($0.preferred) } ?? "unavailable",
                        "supported_devices": usage.map { $0.supported.map { device($0) } } ?? []
                    ])
                }
            case .program(let program):
                func visit(_ block: MLModelStructure.Program.Block, path: String) {
                    for (index, operation) in block.operations.enumerated() {
                        let current = "\(path)/op/\(index)"
                        let usage = plan.deviceUsage(for: operation)
                        operations.append([
                            "operation": operation.operatorName,
                            "structure_path": current,
                            "usage_available": usage != nil,
                            "preferred_device": usage.map { device($0.preferred) } ?? "unavailable",
                            "supported_devices": usage.map { $0.supported.map { device($0) } } ?? []
                        ])
                        for (childIndex, child) in operation.blocks.enumerated() {
                            visit(child, path: "\(current)/block/\(childIndex)")
                        }
                    }
                }
                // Deterministic traversal lets independent passes join by
                // structure path without mistaking duplicate operator types.
                for name in program.functions.keys.sorted() {
                    visit(program.functions[name]!.block, path: "function/\(name)")
                }
            default:
                throw NSError(domain: "placement-usage", code: 1,
                              userInfo: [NSLocalizedDescriptionKey: "Unsupported Core ML structure: \(url.path)"])
            }
            models.append(["model": String(url.path.dropFirst(root.path.count + 1)), "operations": operations])
        }
        guard !models.isEmpty else {
            throw NSError(domain: "placement-usage", code: 2,
                          userInfo: [NSLocalizedDescriptionKey: "No compiled Core ML models found"])
        }
        let data = try JSONSerialization.data(withJSONObject: [
            "schema": "mesh-onnx.compute-plan-usage.v1",
            "compute_units": "CPUAndNeuralEngine", "models": models,
            "limits": "Missing device usage remains unassigned; it is not CPU, ANE, zero-cost, or evidence that an operation was not executed. Plans describe anticipated placement; physical execution is a separate gate."
        ], options: [.prettyPrinted, .sortedKeys])
        FileHandle.standardOutput.write(data)
        FileHandle.standardOutput.write(Data("\n".utf8))
    }
}
