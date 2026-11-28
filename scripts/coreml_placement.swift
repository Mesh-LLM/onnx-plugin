// Inspect the exact Core ML models emitted by ONNX Runtime, outside timing runs.
import CoreML
import Foundation

@main
struct Placement {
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
        @unknown default: return "unknown"
        }
    }

    static func main() async throws {
        let root = URL(fileURLWithPath: CommandLine.arguments[1])
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuAndNeuralEngine
        var models: [[String: Any]] = []
        for url in compiledModels(root) {
            let plan = try await MLComputePlan.load(contentsOf: url, configuration: configuration)
            var operations: [[String: String]] = []
            switch plan.modelStructure {
            case .neuralNetwork(let network):
                for layer in network.layers {
                    operations.append([
                        "operation": layer.type,
                        "name": layer.name,
                        "preferred_device": plan.deviceUsage(for: layer).map { device($0.preferred) } ?? "unknown"
                    ])
                }
            case .program(let program):
                func visit(_ block: MLModelStructure.Program.Block) {
                    for operation in block.operations {
                        operations.append([
                            "operation": operation.operatorName,
                            "preferred_device": plan.deviceUsage(for: operation).map { device($0.preferred) } ?? "unknown"
                        ])
                        for child in operation.blocks { visit(child) }
                    }
                }
                for function in program.functions.values { visit(function.block) }
            default:
                throw NSError(domain: "placement", code: 1, userInfo: [NSLocalizedDescriptionKey: "Unsupported Core ML structure: \(url.path)"])
            }
            models.append(["model": String(url.path.dropFirst(root.path.count + 1)), "operations": operations])
        }
        guard !models.isEmpty else { throw NSError(domain: "placement", code: 2, userInfo: [NSLocalizedDescriptionKey: "No compiled Core ML models found"]) }
        let data = try JSONSerialization.data(withJSONObject: ["compute_units": "CPUAndNeuralEngine", "models": models], options: [.prettyPrinted, .sortedKeys])
        FileHandle.standardOutput.write(data)
        FileHandle.standardOutput.write(Data("\n".utf8))
    }
}
