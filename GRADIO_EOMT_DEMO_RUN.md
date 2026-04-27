# CorrCLIP EoMT Gradio Demo

## Start

```bash
cd /root/autodl-tmp/CORRCLIP_CUSTOMER_OFFLINE_WITH_DATA_CPU_20260402
/root/miniconda3/envs/corrclip/bin/python demo_gradio_eomt.py --host 0.0.0.0 --port 7860
```

## Background Start

```bash
cd /root/autodl-tmp/CORRCLIP_CUSTOMER_OFFLINE_WITH_DATA_CPU_20260402
mkdir -p work_dirs/gradio_demo
setsid /root/miniconda3/envs/corrclip/bin/python demo_gradio_eomt.py --host 0.0.0.0 --port 7860 > work_dirs/gradio_demo/demo_gradio_eomt.log 2>&1 < /dev/null &
echo $! > work_dirs/gradio_demo/demo_gradio_eomt.pid
```

## Stop

```bash
cd /root/autodl-tmp/CORRCLIP_CUSTOMER_OFFLINE_WITH_DATA_CPU_20260402
kill "$(cat work_dirs/gradio_demo/demo_gradio_eomt.pid)"
```

## Route

- Config: `configs/cfg_voc21.py`
- Mask generator: `eomt`
- Probability threshold: `0.15`
- Training: none

## Output

Upload one image. The page returns:

- original image
- semantic mask
- overlay visualization
- predicted VOC21 classes

## Access

If the platform exposes port `7860`, open that platform URL.

If direct port exposure is unavailable, create a local SSH tunnel:

```powershell
ssh -p 38642 -L 7860:127.0.0.1:7860 root@connect.nmb2.seetacloud.com
```

Then open:

```text
http://127.0.0.1:7860
```
