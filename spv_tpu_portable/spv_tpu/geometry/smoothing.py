"""
TPU-accelerated subpixel smoothing for permittivity arrays.
Evaluates directly in (Nz_chunk, Ny, Nx) layout using (1, Ny, Nx) + (Nz_chunk, 1, 1) broadcasting
and fixed-size z-chunk padding so XLA compiles only once per grid.
"""

from __future__ import annotations

from typing import Callable
import jax
import jax.numpy as jnp
import numpy as np


def evaluate_permittivity_grid(
    eps_point_fn: Callable[[jnp.ndarray, jnp.ndarray, jnp.ndarray], jnp.ndarray],
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    dx: float,
    eps_averaging: bool = True,
    subpixel_n: int = 4,
    anisotropic: bool = False,
    z_chunk_size: int = 16,
    layout: str = "xyz",
) -> np.ndarray:
    """
    3次元グリッド (xs, ys, zs) 上で誘電率分布 ε(x, y, z) を TPU/JAX 上で高速評価する。
    (Nz_chunk, Ny, Nx) で計算してホスト NumPy 配列へストリーミング転送し、
    最終チャンクを固定長にパディングすることで末尾での XLA 再コンパイルを回避する。

    Parameters
    ----------
    layout : str
        "zyx" -> shape (n_comp, Nz, Ny, Nx) (TPU カーネル向けゼロコピー)
        "xyz" -> shape (n_comp, Nx, Ny, Nz) (後方互換)
    """
    xs_j = jnp.asarray(xs, dtype=jnp.float32)
    ys_j = jnp.asarray(ys, dtype=jnp.float32)
    zs_j = jnp.asarray(zs, dtype=jnp.float32)

    nx, ny, nz = len(xs), len(ys), len(zs)
    n_comp = 3 if anisotropic else 1
    layout_l = str(layout).lower()
    if layout_l not in ("zyx", "xyz"):
        raise ValueError(f"Unsupported layout: {layout!r}. Expected 'zyx' or 'xyz'.")

    if layout_l == "zyx":
        eps_out = np.empty((n_comp, nz, ny, nx), dtype=np.float32)
    else:
        eps_out = np.empty((n_comp, nx, ny, nz), dtype=np.float32)

    if not eps_averaging or subpixel_n <= 1:
        eff_chunk = max(1, min(int(z_chunk_size), nz))
        half_dx = 0.5 * float(dx)

        @jax.jit
        def _eval_slice_binary(z_slice: jnp.ndarray) -> jnp.ndarray:
            nz_c = z_slice.shape[0]
            xx = jnp.broadcast_to(xs_j[None, None, :], (1, ny, nx))
            yy = jnp.broadcast_to(ys_j[None, :, None], (1, ny, nx))
            zz = z_slice[:, None, None]
            if anisotropic:
                ex = jnp.broadcast_to(eps_point_fn(xx + half_dx, yy, zz).astype(jnp.float32), (nz_c, ny, nx))
                ey = jnp.broadcast_to(eps_point_fn(xx, yy + half_dx, zz).astype(jnp.float32), (nz_c, ny, nx))
                ez = jnp.broadcast_to(eps_point_fn(xx, yy, zz + half_dx).astype(jnp.float32), (nz_c, ny, nx))
                return jnp.stack([ex, ey, ez], axis=0)  # (3, Nz_chunk, Ny, Nx)
            eps_val = jnp.broadcast_to(
                eps_point_fn(xx, yy, zz).astype(jnp.float32),
                (nz_c, ny, nx),
            )
            return eps_val[None, ...]  # (1, Nz_chunk, Ny, Nx)

        for i0 in range(0, nz, eff_chunk):
            i1 = min(i0 + eff_chunk, nz)
            valid_len = i1 - i0
            z_sub = zs_j[i0:i1]
            if valid_len < eff_chunk:
                pad_n = eff_chunk - valid_len
                z_sub = jnp.concatenate([z_sub, jnp.repeat(z_sub[-1:], pad_n, axis=0)], axis=0)
            chunk_np = np.asarray(_eval_slice_binary(z_sub), dtype=np.float32)[:, :valid_len, :, :]
            if layout_l == "zyx":
                eps_out[:, i0:i1, :, :] = chunk_np
            else:
                eps_out[:, :, :, i0:i1] = np.transpose(chunk_np, (0, 3, 2, 1))
        return eps_out

    offsets_1d = (jnp.arange(subpixel_n, dtype=jnp.float32) + 0.5) / float(subpixel_n) - 0.5
    offsets_1d = offsets_1d * float(dx)
    ox, oy, oz = jnp.meshgrid(offsets_1d, offsets_1d, offsets_1d, indexing="ij")
    sub_offsets = jnp.stack([ox.ravel(), oy.ravel(), oz.ravel()], axis=-1)  # (N^3, 3)

    eff_chunk = max(1, min(8, int(z_chunk_size) // 2, nz))
    half_dx = 0.5 * float(dx)

    def _eval_farjadpour_component(
        xx_c: jnp.ndarray,
        yy_c: jnp.ndarray,
        zz_c: jnp.ndarray,
        nz_c: int,
        comp_axis: int,
    ) -> jnp.ndarray:
        """
        Farjadpour (Meep) 方式の界面法線ベース異方性サブピクセル平均:
          inv_eps_eff_i = n_i^2 * <1/eps> + (1 - n_i^2) / <eps>
        法線 n = (nx, ny, nz) はサブピクセル格子内の誘電率勾配モーメントから算出する。
        """
        def _carry_aniso(acc, off: jnp.ndarray):
            sum_eps, sum_inv_eps, gx, gy, gz = acc
            val = jnp.broadcast_to(
                eps_point_fn(xx_c + off[0], yy_c + off[1], zz_c + off[2]).astype(jnp.float32),
                (nz_c, ny, nx),
            )
            return (
                sum_eps + val,
                sum_inv_eps + 1.0 / val,
                gx + val * off[0],
                gy + val * off[1],
                gz + val * off[2],
            ), None

        z0 = jnp.zeros((nz_c, ny, nx), dtype=jnp.float32)
        (tot_eps, tot_inv, gx, gy, gz), _ = jax.lax.scan(_carry_aniso, (z0, z0, z0, z0, z0), sub_offsets)
        n_pts = float(sub_offsets.shape[0])
        eps_arith = tot_eps / n_pts
        inv_eps_mean = tot_inv / n_pts

        g_norm_sq = gx * gx + gy * gy + gz * gz
        g_comp = gx if comp_axis == 0 else (gy if comp_axis == 1 else gz)
        safe_norm = jnp.where(g_norm_sq > 1e-20, g_norm_sq, 1.0)
        n_sq = jnp.where(g_norm_sq > 1e-20, (g_comp * g_comp) / safe_norm, 0.0)

        inv_eff = n_sq * inv_eps_mean + (1.0 - n_sq) / jnp.maximum(eps_arith, 1e-12)
        return 1.0 / jnp.maximum(inv_eff, 1e-12)

    @jax.jit
    def _eval_slice_subpixel(z_slice: jnp.ndarray) -> jnp.ndarray:
        nz_c = z_slice.shape[0]
        xx = jnp.broadcast_to(xs_j[None, None, :], (1, ny, nx))
        yy = jnp.broadcast_to(ys_j[None, :, None], (1, ny, nx))
        zz = z_slice[:, None, None]

        if anisotropic:
            # 各電場成分の厳密な Yee 半格子位置で Farjadpour 異方性サブピクセル平均を評価
            eps_x = _eval_farjadpour_component(xx + half_dx, yy, zz, nz_c, comp_axis=0)
            eps_y = _eval_farjadpour_component(xx, yy + half_dx, zz, nz_c, comp_axis=1)
            eps_z = _eval_farjadpour_component(xx, yy, zz + half_dx, nz_c, comp_axis=2)
            return jnp.stack([eps_x, eps_y, eps_z], axis=0)

        def _carry_fn(acc, off: jnp.ndarray):
            sum_eps = acc
            val = jnp.broadcast_to(
                eps_point_fn(xx + off[0], yy + off[1], zz + off[2]).astype(jnp.float32),
                (nz_c, ny, nx),
            )
            return sum_eps + val, None

        init_acc = jnp.zeros((nz_c, ny, nx), dtype=jnp.float32)
        total_eps, _ = jax.lax.scan(_carry_fn, init_acc, sub_offsets)
        eps_arith = total_eps / float(sub_offsets.shape[0])
        return eps_arith[None, ...]

    for i0 in range(0, nz, eff_chunk):
        i1 = min(i0 + eff_chunk, nz)
        valid_len = i1 - i0
        z_sub = zs_j[i0:i1]
        if valid_len < eff_chunk:
            pad_n = eff_chunk - valid_len
            z_sub = jnp.concatenate([z_sub, jnp.repeat(z_sub[-1:], pad_n, axis=0)], axis=0)
        chunk_np = np.asarray(_eval_slice_subpixel(z_sub), dtype=np.float32)[:, :valid_len, :, :]
        if layout_l == "zyx":
            eps_out[:, i0:i1, :, :] = chunk_np
        else:
            eps_out[:, :, :, i0:i1] = np.transpose(chunk_np, (0, 3, 2, 1))

    return eps_out


def evaluate_extruded_slab_permittivity_grid(
    eps_xy_fn: Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray],
    z_center: float,
    thickness: float,
    eps_clad: float,
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    dx: float,
    eps_averaging: bool = True,
    subpixel_n: int = 4,
    layout: str = "zyx",
) -> np.ndarray:
    """
    z 方向に一様な押出スラブ構造 (type 6 Bowtie PhC, type 0 2D PhC, 等厚 type 5 等) 向けの
    2D×1D 分離高速誘電率生成。
    2D 面内 (Ny, Nx) で N×N サブピクセル平均を 1 回だけ評価し、z 方向の解析的なスラブ占有率と
    合成することで、3D 全面評価と比較して大幅に高速化する。
    """
    layout_l = str(layout).lower()
    if layout_l not in ("zyx", "xyz"):
        raise ValueError(f"Unsupported layout: {layout!r}. Expected 'zyx' or 'xyz'.")

    xs_j = jnp.asarray(xs, dtype=jnp.float32)
    ys_j = jnp.asarray(ys, dtype=jnp.float32)
    nx, ny = len(xs), len(ys)

    if not eps_averaging or subpixel_n <= 1:
        @jax.jit
        def _eval_2d_binary() -> jnp.ndarray:
            xx = jnp.broadcast_to(xs_j[None, :], (ny, nx))
            yy = jnp.broadcast_to(ys_j[:, None], (ny, nx))
            return eps_xy_fn(xx, yy).astype(jnp.float32)

        eps_2d = np.asarray(_eval_2d_binary(), dtype=np.float32)
        f_z = (np.abs(np.asarray(zs, dtype=np.float64) - float(z_center)) <= 0.5 * float(thickness)).astype(
            np.float32
        )
    else:
        offsets_1d = ((jnp.arange(subpixel_n, dtype=jnp.float32) + 0.5) / float(subpixel_n) - 0.5) * float(dx)
        ox, oy = jnp.meshgrid(offsets_1d, offsets_1d, indexing="ij")
        sub_xy = jnp.stack([ox.ravel(), oy.ravel()], axis=-1)  # (N^2, 2)

        @jax.jit
        def _eval_2d_subpixel() -> jnp.ndarray:
            xx = jnp.broadcast_to(xs_j[None, :], (ny, nx))
            yy = jnp.broadcast_to(ys_j[:, None], (ny, nx))

            def _acc_fn(sum_eps: jnp.ndarray, off: jnp.ndarray):
                val = eps_xy_fn(xx + off[0], yy + off[1]).astype(jnp.float32)
                return sum_eps + val, None

            total_eps, _ = jax.lax.scan(_acc_fn, jnp.zeros((ny, nx), dtype=jnp.float32), sub_xy)
            return total_eps / float(sub_xy.shape[0])

        eps_2d = np.asarray(_eval_2d_subpixel(), dtype=np.float32)
        z_arr = np.asarray(zs, dtype=np.float64)
        z_lo = float(z_center) - 0.5 * float(thickness)
        z_hi = float(z_center) + 0.5 * float(thickness)
        overlap = np.clip(
            np.minimum(z_arr + 0.5 * float(dx), z_hi) - np.maximum(z_arr - 0.5 * float(dx), z_lo),
            0.0,
            float(dx),
        )
        f_z = (overlap / max(float(dx), 1e-12)).astype(np.float32)

    eps_zyx = f_z[:, None, None] * eps_2d[None, :, :] + (1.0 - f_z[:, None, None]) * float(eps_clad)
    if layout_l == "zyx":
        return eps_zyx[None, ...].astype(np.float32, copy=False)
    return np.ascontiguousarray(np.transpose(eps_zyx, (2, 1, 0)))[None, ...].astype(np.float32, copy=False)
