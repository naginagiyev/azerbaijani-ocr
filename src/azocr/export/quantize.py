import numpy as np
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_dynamic, quantize_static

class LineReader(CalibrationDataReader):
    def __init__(self, batches):
        self.batches = iter(batches)

    def get_next(self):
        batch = next(self.batches, None)
        return None if batch is None else {"image": batch}

def quantize_weights(fp32_path, int8_path):
    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8)

def quantize_full(fp32_path, int8_path, batches):
    quantize_static(str(fp32_path), str(int8_path), LineReader([np.ascontiguousarray(batch) for batch in batches]),
                    quant_format=QuantFormat.QDQ, per_channel=True, weight_type=QuantType.QInt8,
                    activation_type=QuantType.QUInt8, reduce_range=True)
