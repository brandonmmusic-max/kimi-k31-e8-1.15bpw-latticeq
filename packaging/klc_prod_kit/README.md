# Kimi-K3.1-Pro-E8-1.15bpw KLC Production Kit

Status: **staged** (ready for cutover; does not alter active production units until `switch_to_kimi_prod.sh` is executed).

## Architecture

1. **Flare v0.7.1 model server (`klc-deepseek-prod.service`, internal `127.0.0.1:8009`)**:
   - Serves signed package `/media/brandonmusic/lawdawg/kimi31-flare-signed/gb202-tp5-202612090047/model.safetensors` across all five RTX PRO 6000 Blackwell GPUs (`TP=5/DCP=5`, pinned by PCI UUID).
   - Uses `--memory-limit -5120M` in `flare-kimi-prod.args` to reserve `~8 GiB` free VRAM on GPU 3 so `klc-paddleocr-gpu.service` coexists without OOM while retaining `~900k` active GPU VRAM KV tokens plus `112 GiB` CPU `ZKV1` host RAM prefix cache. (Set `--memory-limit -1536M` if PaddleOCR is moved to CPU and full `1.09M` GPU KV is desired.)
2. **Compatibility Gateway (`klc-kimi-gateway.service`, public KLC port `127.0.0.1:8000 -> :8009`)**:
   - Advertises both `Kimi-K3.1-Pro` and legacy alias `klc-v4.1-flash` on `/v1/models` and rewrites `klc-v4.1-flash` calls to `Kimi-K3.1-Pro` so all existing KLC consumer units operate unchanged.
   - Strips sampling override parameters disallowed by the signed Flare package (`temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `presence_penalty`, `frequency_penalty`, `store`).
   - Normalizes thinking controls (`enable_thinking=False -> reasoning_effort="none"`, `reasoning_effort="high" -> "max"`).
   - Automatically retries Flare's transient XTML parser `HTTP 500` responses (up to 2 retries before headers are sent).
3. **KLC Backend Profile (`BACKEND_PROFILE=kimi-k3.1-pro` in `app/core/backend_profile.py`)**:
   - Installed via drop-in `40-kimi31.conf` on cutover.
   - Keeps `reasoning_effort="max"` thinking enabled for planning, whole-document drafting, expansion, rebuttal, and voice stages, while disabling thinking (`enable_thinking=False`) on machine-consumed stages (`extract` / `PropositionGate` L3 `json_schema`, `critique`, `tighten`, `polish`) to avoid verification budget exhaustion.

## Cutover and Rollback

Preview cutover without changing any live service:

```bash
/home/brandonmusic/KLC_SANDBOXES/kimi31-klc-prod-kit/switch_to_kimi_prod.sh --dry-run
```

Promote Kimi-K3.1-Pro-E8-1.15bpw to KLC production (snapshots existing DeepSeek unit into `rollback/latest/`):

```bash
/home/brandonmusic/KLC_SANDBOXES/kimi31-klc-prod-kit/switch_to_kimi_prod.sh
```

Roll back to the previous DeepSeek-V4.1-Flash production configuration:

```bash
/home/brandonmusic/KLC_SANDBOXES/kimi31-klc-prod-kit/rollback_to_deepseek_prod.sh
```
