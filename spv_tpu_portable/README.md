# Google Colaboratory & `spv_tpu` 導入・使用ガイド

本フォルダ（`spv_tpu_portable`）は、他の Antigravity プロジェクトへそのままコピーして **Google Colaboratory（特に TPU ランタイム）** と **3D FDTD + Harminv 共振モード解析パッケージ `spv_tpu`** を利用するためのポータブルセットです。

---

## 1. 概要

### `spv_tpu` とは
`spv_tpu` は、フォトニック結晶やマイクロディスク等の光共振器を対象に、Google Colab TPU（v5e-1 / v6e-1 / v2-8 等）上で高速な 3D FDTD シミュレーションと本家 `harminv` CLI による共振モード解析（周波数 $f$・$Q$ 値・実効モード体積 $V_{\mathrm{eff}}$・電界/エネルギー密度断面プロファイル）を一気通貫で実行する自己完結型 Python パッケージです。外部の `spv` / `spv_gpu` に依存せず、`spv_tpu/` 単体で動作します。

主な TPU 最適化機能:
1. **TPU VPU `(8, 128)` タイル整合 `(Nz, Ny, Nx)` レイアウト**: `Nx` を 128 の倍数、`Ny` を 8（または `8 × シャード数`）の倍数へ自動アラインし、HBM・帯域ロスを抑制。
2. **Zero-`jnp.roll` スライス差分 + Yee 厳密鏡像境界**: HBM コピーを避け、`pz=+1` (PMC) / `pz=-1` (PEC) 対称性を厳密化。
3. **境界スラブ CFS-CPML（既定）**: 3D 全体への補助場確保を避け、境界スラブのみで広帯域吸収と HBM 節約を両立。
4. **マルチチップ TPU `y` 軸空間分割 (`shard_map` + `lax.ppermute`)**: 複数 TPU チップ環境（例: `v2-8`, `v5e-8`, `v6e-8`）で自動的に領域分割を実行。
5. **XLA 永続コンパイルキャッシュ + ホスト多コア Harminv 並列化**: 同一グリッド形状のステップ間で再コンパイルを回避し、TPU VM の全 vCPU で `harminv` CLI を並列実行。

### 同梱ファイル構成
```text
spv_tpu_portable/
├── README.md                  # 本ドキュメント（概要・使い方）
├── colab_tpu_run.ipynb        # Google Colab ブラウザ実行用ノートブック
└── spv_tpu/                   # spv_tpu パッケージ本体（自己完結）
    ├── __init__.py
    ├── config.py              # 構造・計算設定、TPU ハードウェア検出・自動パラメータ導出
    ├── pipeline.py            # STEP 1 -> 2 -> 2.5 -> 3 全自動パイプライン & 可視化
    ├── validate_vs_meep.py    # 段階検証・TPU スループットベンチマーク (V1〜V5)
    ├── colab_tpu_run.ipynb    # パッケージ同梱版のノートブック
    ├── geometry/
    │   ├── shapes.py          # SDF 基本形状定義
    │   ├── smoothing.py       # サブピクセル誘電率平滑化
    │   └── structures.py      # 構造タイプ別 3D 誘電率生成
    ├── solver/
    │   ├── symmetry.py        # 鏡像対称パリティ・2D断面展開
    │   └── tpu_runner.py      # TPU 最適化 JAX FDTD カーネル・CPML・DFT
    └── analysis/
        ├── harminv_cli.py     # 本家 harminv CLI ラッパー（SVD フォールバック付）
        └── select_modes.py    # モードクラスタリング・選別・結果保存
```

---

## 2. 他の Antigravity プロジェクトへの導入手順

1. **フォルダのコピー**: 本フォルダ `spv_tpu_portable` ごと（または中の `spv_tpu/` と `README.md`, `colab_tpu_run.ipynb` を）別プロジェクトのワークスペース直下へコピーします。
2. **`google-colab` プラグインの確認**: Antigravity で Google Colaboratory を自動操作する場合は、`google-colab` MCP プラグインが有効かつ Google アカウントでサインイン済みであることを確認してください（未ログイン時は Plugins Manager から再認証）。
3. **Antigravity への指示例**: 別プロジェクトのチャットで「`spv_tpu_portable/README.md` を参照して Google Colab TPU 上で `spv_tpu` を実行して」と指示すると、エージェントが手順に沿って構築・実行できます。

---

## 3. Google Colaboratory の使い方

### 方法 A: Antigravity の `google-colab` MCP ツールから操作する（推奨・自動化向け）

Antigravity エージェントは `google-colab` MCP サーバーのツールを使って、ローカルコードから直接 Colab ランタイムを起動し Python コードを実行できます。

1. **利用可能ランタイムの確認と作成**:
   - まず `list_runtimes` で既存の稼働中ランタイムを確認し、使えるものがあれば再利用します（作成は時間がかかりクオータも消費するため）。
   - 新規作成する場合は `list_runtime_specs` でユーザーが利用可能な TPU スペック（例: `variant: "VARIANT_TPU"`, `accelerator: "V5E"` 等）を確認し、`create_runtime`（UUID4 の `requestId` 指定推奨）で作成します。
2. **セッションの作成**:
   - `create_session` で対象 `runtime` 上にセッション（`runtimes/{runtime_id}/sessions/{session_id}`）を作成します。変数や `import` 状態はこのセッション内で保持されます。
   - 並列処理したい場合はタスクごとに別セッションを作成します。
3. **コード実行 (`execute_code`)**:
   - `session` を指定し、呼び出しごとに新しい UUID4 の `executionId` を渡して実行します。
   - 600 秒で `DEADLINE_EXCEEDED` が返った場合でもカーネル上では実行が継続しているため、**同じ `session` と同じ `executionId` で再実行**すると再アタッチして出力を取得できます。
   - 注意: `execute_code` はテキスト出力のみ返します（画像・ファイルは返りません）。大きなファイルの受け渡しには base64 エンコードを出力せず、Google Drive マウント、GitHub、または `get_runtime` で取得する接続情報（`connectionInfo.url` と `X-Colab-Runtime-Proxy-Token` ヘッダー）を用いた HTTP 転送を利用してください。
4. **後片付け**:
   - 作業完了後は `delete_session` でセッションを閉じ、不要になったランタイムは `delete_runtime` で解放します。

#### MCP 経由で実行する際の Colab 環境初期化スニペット
`execute_code` の最初に以下を実行すると、Colab の TPU 環境を壊さずに `spv_tpu` と `harminv` CLI を準備できます。

```python
import importlib.util, os, shutil, subprocess, sys

# 1. 不足パッケージのみ補完（Colab プリインストールの jax / libtpu は上書きしない）
missing = [p for p in ("pandas", "matplotlib", "numpy") if importlib.util.find_spec(p) is None]
if missing:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=False)

# 2. 本家 harminv CLI の導入
if shutil.which("harminv") is None:
    subprocess.run("apt-get update -qq && apt-get install -y -qq harminv", shell=True, check=False)

# 3. XLA 永続コンパイルキャッシュの有効化
XLA_CACHE_DIR = "/tmp/spv_tpu_xla_cache"
os.makedirs(XLA_CACHE_DIR, exist_ok=True)
os.environ["JAX_COMPILATION_CACHE_DIR"] = XLA_CACHE_DIR

import jax
jax.config.update("jax_compilation_cache_dir", XLA_CACHE_DIR)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
print("Backend:", jax.default_backend(), "Devices:", jax.devices())
```

### 方法 B: `colab_tpu_run.ipynb` を Google Colab UI で実行する

1. `colab_tpu_run.ipynb` を Google Colab で開きます。
2. メニューの **「ランタイム > ランタイムのタイプを変更 > ハードウェアアクセラレータ」** から **TPU（v5e-1 / v6e-1 等）** を選択します。
3. セル 1（環境セットアップ & `harminv` インストール）→ セル 2（Drive マウント & `spv_tpu` 読み込み）→ セル 3（`cfg` / `backend` 設定）→ セル 4（`epchk` 断面プレビュー）→ セル 5（全自動パイプライン実行）を上から順に実行します。
   - ローカルのカスタマイズ済み `spv_tpu/` を使う場合は、Colab の `/content/spv_tpu` 等へ配置し、`sys.path.insert(0, "/content")` で読み込むようにしてください（セル 2 はカレント/親ディレクトリに `spv_tpu/` があれば自動優先し、無ければ GitHub リポジトリを取得します）。

---

## 4. `spv_tpu` の使い方

### 最小実行例

```python
import sys
sys.path.insert(0, "/path/to/spv_tpu_portable")  # spv_tpu の親ディレクトリを指定

from spv_tpu.config import (
    get_default_config,
    make_preset_config,
    derive_parameters,
    detect_tpu_hardware,
    validate_config,
)
from spv_tpu.pipeline import run_spv_pipeline

# 方法1: 既定設定を取得して上書き
cfg, backend = get_default_config()
cfg.pop("accuracy", None)  # quality を有効化（accuracy があると quality より優先される）
cfg.update(
    structure_type=6,
    f_range=(0.55, 0.75),
    parities=["+", "-"],
    quality="standard",      # "fast" | "standard" | "high"
    n_modes_select=3,
    Q_expected=1e4,
    run_mode="ALL",          # "ALL" | "HARMINV" | "MODE"
    output_dir="./spv_tpu_results",
)

# 方法2: プリセット関数で簡易構築する場合
# cfg, backend = make_preset_config(structure_type=6, quality="standard", output_dir="./spv_tpu_results")

# ハードウェア検出・パラメータ自動導出・設定チェック
hw_info = detect_tpu_hardware()
derived = derive_parameters(cfg, backend, hw_info=hw_info)
warnings = validate_config(cfg, backend, derived=derived)
for w in warnings:
    print("Warning:", w)

# STEP 1 -> STEP 2 -> STEP 2.5 -> STEP 3 パイプライン実行
result = run_spv_pipeline(cfg=cfg, backend=backend, resume_dir=None)
print("出力先:", result["output_dir"])
print(result["summary_df"])
```

### 対応している構造タイプ (`structure_type`)

| `structure_type` | 構造名 | 主な `cfg["structure"]` パラメータ |
| :--- | :--- | :--- |
| `6` | Singular Bowtie PhC（既定） | `n`, `a`, `r_ratio`, `slab_ratio`, `N_ring`, `twist_deg`, `core_r_ratio`, `gap_ratio`, `bowtie_angle` |
| `3` | Microdisk | `n`, `Disk_R`, `Disk_t`, `Sac_t`, `Sac_D`, `Out_D` |
| `4` | Rough Microdisk | `n`, `Disk_R`, `Disk_t`, `Cir_reso`, `Dev_rate` など |
| `5` | Waveguide-coupled Disk | `n`, `Disk_R`, `Disk_t`, `Gap`, `Wg_w`, `Wg_t` など |
| `0` | 2D PhC（V2 検証用） | `n`, `period`, `r_ratio`, `slab_ratio`, `Nx`, `Ny`, `defN` |

### 主要な `backend` 設定（TPU 向け推奨値）

```python
backend.update(
    dtype="float32",           # TPU は float32 推奨（bfloat16 は位相精度劣化のため非推奨）
    max_tpu_mem_frac=0.75,     # HBM 上限の 75% 以内に解像度 res を自動抑制
    x64_refine=False,          # TPU はハードウェア float64 非対応
    allow_tpu_x64=False,
    chunk_steps=2000,          # XLA lax.scan のチャンク長
    scan_unroll=2,
    subpixel_n=4,              # 4x4x4 サブピクセル体積分率平均
    pml_mode="cpml",           # "cpml"（境界スラブ CFS-CPML, 推奨）| "sponge"
    align_tpu_tiles=True,      # (8 x 128) VPU タイルアラインメント
    sharding="auto",           # マルチチップ TPU で自動的に y 軸 shard_map
    xla_cache_dir="/tmp/spv_tpu_xla_cache",
    keep_jit_cache=True,
)
```

### パイプラインの流れと出力ファイル

`run_spv_pipeline` は以下の 4 段階を実行し、`cfg["output_dir"]` 配下のタイムスタンプディレクトリに出力を保存します。
- **STEP 1**: 広帯域パルス励振による FDTD 時間発展（パリティごと）
- **STEP 2**: `harminv` CLI による共振周波数・$Q$ 値抽出、モードクラスタリング・選別
- **STEP 2.5**: 選別モードの高解像度精密化（`merge_refine_mode=False` 時）
- **STEP 3**: 精密化周波数での 2D 断面 DFT 計算、$V_{\mathrm{eff}}$・$Q/V$ 算出、モードプロファイル描画

主な出力ファイル:
- `summary.csv`: 選出・精密化された共振モード一覧（周波数, $Q$, $V_{\mathrm{eff}}$, $Q/V$, プロファイルパス等）
- `epchk_*.png`: 誘電率分布の 3 断面（xy, xz, yz）確認画像
- `harminv_*.png` / ログ: Harminv 検出分布プロットおよび Meep 互換ログ
- `mode_<idx>_f<freq>_<sym>_slices.png` / `.npz`: 各モードの電界・エネルギー密度断面プロファイルと数値配列
- チェックポイント JSON: 中断した場合は `run_spv_pipeline(cfg, backend, resume_dir="<出力ディレクトリ>")` で再開可能

### 段階検証・ベンチマーク (`validate_vs_meep.py`)

動作確認や TPU 性能測定には以下の検証関数を使用できます。

```python
from spv_tpu.validate_vs_meep import (
    validate_v1_permittivity,    # サブピクセル平滑化誘電率の L2 誤差 (< 2%)
    validate_v4_harminv_cli,     # 本家 harminv CLI 単体精度検証
    validate_mirror_bc_and_cpml, # pz=+1(PMC)/-1(PEC) 鏡像対称 & CPML 安定性
    validate_v5_speed_benchmark, # TPU スループット & 推定 HBM 帯域幅ベンチマーク
)
```

---

## 5. 注意事項・トラブルシューティング

- **JAX / libtpu を再インストール・上書きしない**: Colab TPU ランタイムには互換性の取れた `jax` と `libtpu` がプリインストールされています。`pip install --upgrade jax` 等を行うと TPU が認識できなくなる場合があります。
- **`float64` は使わない**: TPU（v5e / v6e 等）はハードウェア `float64` に非対応のため、`x64_refine=False`, `allow_tpu_x64=False`, `dtype="float32"` のまま使用してください。
- **`harminv` CLI が見つからない場合**: `apt-get install -y harminv` で導入できます。導入できない環境では自動的に内蔵の Matrix-Pencil SVD フォールバックが使用されます。
- **`quality` と `accuracy` の優先順位**: `DEFAULT_CFG` には `accuracy` キーが含まれているため、`quality="fast" | "standard" | "high"` を使いたい場合は `cfg.pop("accuracy", None)` を実行するか `make_preset_config()` を利用してください。
