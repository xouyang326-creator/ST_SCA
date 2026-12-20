"""Print runtime settings for comparing PyCharm Run and PowerShell."""
import json
import os
import sys

import numpy as np
import torch


def main():
    report = {
        'python': sys.executable,
        'python_version': sys.version,
        'cwd': os.getcwd(),
        'numpy_version': np.__version__,
        'torch_version': torch.__version__,
        'torch_threads': torch.get_num_threads(),
        'torch_interop_threads': torch.get_num_interop_threads(),
        'cuda_available': torch.cuda.is_available(),
        'environment': {key: os.environ.get(key) for key in (
            'CONDA_PREFIX', 'PATH', 'PYTHONPATH', 'OMP_NUM_THREADS',
            'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
            'OMP_WAIT_POLICY', 'KMP_BLOCKTIME', 'CUDA_VISIBLE_DEVICES')},
    }
    # Initialise the BLAS runtime before inspecting its thread configuration.
    np.linalg.inv(np.eye(51))
    try:
        from threadpoolctl import threadpool_info
        report['threadpools'] = threadpool_info()
    except ImportError:
        report['threadpools'] = 'threadpoolctl unavailable'
    try:
        import psutil
        process = psutil.Process()
        report['process'] = {
            'priority': int(process.nice()),
            'cpu_affinity': process.cpu_affinity(),
            'threads': process.num_threads(),
        }
    except ImportError:
        report['process'] = 'psutil unavailable'
    print(json.dumps(report, ensure_ascii=True, indent=2))


if __name__ == '__main__':
    main()
