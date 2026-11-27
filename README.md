# find-bgm（DSH 侧）

2026-10-10 从本机 ZCode 工作区接管，脚本内路径已改为相对本目录（`HERE + '/…'`）；
`news_audio.wav` / `news_intro_30s.wav` / 两个 MIDI 草稿一并搬来，其余生成产物（v3/v3b/organ_v2 等 wav）仍留在原目录。
**音频素材不入库**（见 `.gitignore`），需要时用 `bili_audio.py` / `fetch_news_audio.py` 重新拉。

## 入口

| 脚本 | 用法 |
|---|---|
| `bili_pull.py` | `view BV...` / `hot BV... [--oid aid] [--pages N] [--sleep 3]` / `url BV... [--oid aid]` / `parse <目录或json>` |
| `bili_browser.py` | `login`（弹调试 Chrome 请用户扫码）→ `whoami` 验登录 → `pull --oid <aid> --mode 2 --pages N --sleep 3`（**拿全量走这条**） |
| `bili_audio.py` | 扒任意 B站视频的 DASH 音频 → 单声道 WAV |
| `bgm_match.py` | 两段音频比对：自带正/负对照 + σ + VERDICT 行 |
| `compare_bgm.py` | 本案复算脚本（色度 × 跨调性 × 跨变速 × 滑动相关），直接 `python compare_bgm.py` |
| `shazam_core_id.py` / `shazam_control.py` | Shazam 指纹识别 / 正对照 |
| `analyze_timbre.py`、`extract_melody_v3.py`、`render_v3b.py`、`extend_piece.py`、`musicgen_cont2.py` 等 | 音色测量、扒谱、按实测参数渲染、MusicGen 续写（本案产物线） |

## 规矩

- B站：**绝不碰 cookie**（登录态由浏览器自己带）；**≥3 秒/页**；412 立刻停手等，别试探。
- 先探活：`python bili_pull.py view BV18Djs6AEw7`；412 多半是梯子绕外（出口 IP 得是国内）。
- 音频比对：任何"匹配成功"要同时满足 峰值≥5σ + 平凡变换 + 破坏结构后分数显著下降。
- 依赖已就位：numpy / soundfile / av / mido / shazamio_core / torch / yt_dlp / websocket-client（**不需要** scipy、librosa）。
- `_selftest\`（匿名接口）、`_selftest_browser\`（未登录浏览器链路）、`_verify_login\`（登录态 4 页全量）是 2026-10-10 的实测留证，可随时 `bili_pull.py parse` 复核。

细节写在技能 `bilibili-comments` 与 `find-video-bgm` 里；原工作区的笔记只读、不再分发。
