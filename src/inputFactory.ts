import type { ModelInputSpec, TensorDataType } from "./types";

interface OrtTensorMetadata {
  name: string;
  isTensor: boolean;
  type?: string;
  shape?: ReadonlyArray<number | string>;
}

interface TfTensorMetadata {
  name: string;
  dtype: string;
  shape: ReadonlyArray<number | null>;
}

function sanitizeDims(
  shape: ReadonlyArray<number | string | null | undefined> | undefined,
  batchSize: number,
  override?: number[]
): number[] {
  if (override && override.length > 0) {
    return override.map((dim) => (dim > 0 ? dim : 1));
  }

  const source = shape && shape.length > 0 ? shape : [batchSize];
  return source.map((dim, index) => {
    if (typeof dim === "number") {
      if (dim > 0) return dim;
      return index === 0 ? batchSize : 1;
    }

    return index === 0 ? batchSize : 1;
  });
}

function normalizeTensorType(dtype: string | undefined): TensorDataType {
  switch (dtype) {
    case "float32":
    case "float64":
    case "float16":
    case "int32":
    case "int16":
    case "int8":
    case "uint8":
    case "uint16":
    case "uint32":
    case "int64":
    case "uint64":
    case "bool":
      return dtype;
    default:
      return "float32";
  }
}

function findInputOverride(name: string, inputSpecs: ModelInputSpec[] | undefined): ModelInputSpec | undefined {
  return inputSpecs?.find((spec) => spec.name === name) ?? inputSpecs?.[0];
}

function tensorSize(shape: readonly number[]): number {
  return shape.reduce((product, dim) => product * Math.max(1, dim), 1);
}

function createOrtData(type: TensorDataType, size: number):
  | Float32Array
  | Float64Array
  | Uint16Array
  | Int32Array
  | Int16Array
  | Int8Array
  | Uint8Array
  | Uint32Array
  | BigInt64Array
  | BigUint64Array {
  switch (type) {
    case "float64":
      return new Float64Array(size);
    case "float16":
      return new Uint16Array(size);
    case "int32":
      return new Int32Array(size);
    case "int16":
      return new Int16Array(size);
    case "int8":
      return new Int8Array(size);
    case "uint8":
    case "bool":
      return new Uint8Array(size);
    case "uint16":
      return new Uint16Array(size);
    case "uint32":
      return new Uint32Array(size);
    case "int64":
      return new BigInt64Array(size);
    case "uint64":
      return new BigUint64Array(size);
    case "float32":
    default:
      return new Float32Array(size);
  }
}

export function createOrtFeeds(params: {
  metadata: readonly OrtTensorMetadata[];
  inputSpecs?: ModelInputSpec[];
  batchSize: number;
  ort: { Tensor: new (type: string, data: unknown, dims: number[]) => unknown };
}): Record<string, unknown> {
  const { metadata, inputSpecs, batchSize, ort } = params;
  const feeds: Record<string, unknown> = {};

  for (const value of metadata) {
    if (!value.isTensor) {
      throw new Error(`Input ${value.name} is not a tensor and is unsupported in this benchmark build.`);
    }

    const override = findInputOverride(value.name, inputSpecs);
    const dims = sanitizeDims(value.shape, batchSize, override?.shape);
    const type = normalizeTensorType(override?.dtype ?? value.type);
    const data = createOrtData(type, tensorSize(dims));
    feeds[value.name] = new ort.Tensor(type, data, dims);
  }

  return feeds;
}

export function createTfjsInputs(params: {
  inputs: readonly TfTensorMetadata[];
  inputSpecs?: ModelInputSpec[];
  batchSize: number;
  tf: { zeros(shape: number[], dtype: "float32" | "int32" | "bool"): unknown };
}): Record<string, unknown> {
  const { inputs, inputSpecs, batchSize, tf } = params;
  const feeds: Record<string, unknown> = {};

  for (const input of inputs) {
    const override = findInputOverride(input.name, inputSpecs);
    const dims = sanitizeDims(input.shape, batchSize, override?.shape);
    const dtype = normalizeTensorType(override?.dtype ?? input.dtype);

    if (dtype !== "float32" && dtype !== "int32" && dtype !== "bool") {
      throw new Error(`TFJS input dtype ${dtype} is not supported in this benchmark build.`);
    }

    feeds[input.name] = tf.zeros(dims, dtype);
  }

  return feeds;
}
