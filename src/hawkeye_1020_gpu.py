"""Nuitka entry point for the self-contained GPU manual tracker package."""

# nuitka-project: --mode=standalone
# nuitka-project: --assume-yes-for-downloads
# nuitka-project: --output-dir={MAIN_DIRECTORY}/../dist
# nuitka-project: --output-filename=hawkeye_1020_gpu.exe
# nuitka-project: --remove-output
# nuitka-project: --windows-console-mode=force
# nuitka-project: --nofollow-import-to=matplotlib
# nuitka-project: --nofollow-import-to=torch
# nuitka-project: --include-data-files={MAIN_DIRECTORY}/../models/yolox-s_diverse45_avg_stage3_decode_5_15_newdata2_noval_negative.onnx=models/yolox-s_diverse45_avg_stage3_decode_5_15_newdata2_noval_negative.onnx
# nuitka-project: --include-data-files={MAIN_DIRECTORY}/../config/calibration.json=config/calibration.json
# nuitka-project: --include-data-files={MAIN_DIRECTORY}/../README.md=README.md
# nuitka-project: --include-data-files={MAIN_DIRECTORY}/../README.zh-CN.md=README.zh-CN.md
# nuitka-project: --include-data-files={MAIN_DIRECTORY}/../requirements-package-gpu.txt=requirements-package-gpu.txt
# nuitka-project: --report={MAIN_DIRECTORY}/../dist/compilation-report-gpu.xml

from hawkeye_1020 import main


if __name__ == "__main__":
    main(require_gpu=False)
