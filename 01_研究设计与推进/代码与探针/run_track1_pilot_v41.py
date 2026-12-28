"""
MenuLLM — 赛道一（四维一般均衡宏观定价模型）SPP v4.1 跨模型家族实验执行器
=========================================================================
严格锁定赛道一（零赛道二微观私人信号调用），支持 DeepSeek (v4-pro LOW) 与
Gemini (4-carbon MEDIUM, 纯 Batch 5 折, max_backfill_direct=0) 在逐字一致的
SPP v4.1 终稿提示词（版本 B：$2,133 + 9 档 $80-$120 价量表 + 纯现状销量毛利行）
与精确正式网格子集上的对称测绘与缓存 100% 复用。

模式：
  --mode dry-run       零 API 核验模块一 8 格提示词
  --mode module1-ab    模块一 A/B 验收闸门（已完成 96/96）
  --mode dry-run-6a    零 API 核验步骤 6A 方案 A 全部 507 次/模型（核查 24 条缓存命中、483 条净新跑与合规断言）
  --mode step6a-run    执行步骤 6A 方案 A（锁定版本 B）：模块二（54+16 格双类经理）+ 模块三（C1/C2/央行沟通）
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

CODE_DIR = pathlib.Path(__file__).resolve().parent
OUT_DIR = CODE_DIR.parent / "实验输出"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from behavioral_ge_solver import C1_HISTORIES, model_c_rho099_params
from ge_4d_persistent_solver import compute_steady_state, macro_aggregates_from_c
from llm_client import CachedGeminiClient, LLMRequest
from prompts import FirmFinancialSnapshot
from prompts_natural import (
    FORMAL_MENU_COST_USD,
    assert_spp_compliant,
    audit_cot_mode,
    build_natural_system_prompt,
    build_natural_user_prompt,
    make_free_fixed_validator,
    make_free_full_validator,
)

# =============================================================================
# 1. 正式跨家族网格坐标（280 + 40 = 320）与步骤 6A 精确子集（54 + 16 = 70）
# =============================================================================

FORMAL_F12_4 = np.array([0.0, 3.0, 6.0, 10.0], dtype=np.float64)
FORMAL_A_5 = np.array([-0.12, -0.06, 0.00, 0.06, 0.12], dtype=np.float64)
FORMAL_GAP_14 = np.array(
    [-0.18, -0.15, -0.12, -0.09, -0.06, -0.03, 0.00, 0.03, 0.06, 0.09, 0.12, 0.15, 0.18, 0.21],
    dtype=np.float64,
)
FORMAL_BETAC_F12_2 = np.array([3.0, 10.0], dtype=np.float64)
FORMAL_BETAC_DC_2 = np.array([-0.06, 0.06], dtype=np.float64)
FORMAL_BETAC_GAP_10 = np.array(
    [-0.15, -0.12, -0.09, -0.06, -0.03, 0.03, 0.06, 0.09, 0.12, 0.15],
    dtype=np.float64,
)
FORMAL_BETAC_GAP_8 = FORMAL_BETAC_GAP_10  # backward-compatible alias

# 步骤 6A 模块 2 缩略骨架（70 格 = 54 + 16，100% 严格子集）
SKEL_F12_3 = np.array([0.0, 3.0, 10.0], dtype=np.float64)
SKEL_A_3 = np.array([-0.12, 0.00, 0.12], dtype=np.float64)
SKEL_GAP_6 = np.array([-0.15, -0.09, -0.03, 0.03, 0.09, 0.15], dtype=np.float64)
SKEL_BETAC_GAP_4 = np.array([-0.09, -0.03, 0.03, 0.09], dtype=np.float64)

# 步骤 6B 精准中密度网格（172 格 = 132 + 40：含 6% 通胀档、3% 细缺口与含 ±12% 的 40 格景气度，严格嵌套 SKEL ⊂ MID ⊂ FULL）
MID_F12_4 = FORMAL_F12_4
MID_A_3 = SKEL_A_3
MID_GAP_11 = np.array(
    [-0.15, -0.12, -0.09, -0.06, -0.03, 0.00, 0.03, 0.06, 0.09, 0.12, 0.15],
    dtype=np.float64,
)
MID_BETAC_GAP_10 = FORMAL_BETAC_GAP_10
MID_BETAC_GAP_8 = MID_BETAC_GAP_10  # backward-compatible alias

# 模块 3 C2 硬预告核心点（4 缺口 x 3 提前期 x 3 reps = 36）
C2_CORE_GAPS = np.array([-0.09, -0.03, 0.00, 0.03], dtype=np.float64)
C2_LEADS = (3, 2, 1)


@dataclass(frozen=True)
class GridCell:
    cell_id: str
    kind: str  # "grid3d" | "betac2x2"
    f12_pct: float
    a_val: float
    gap_val: float
    c_dev: float
    label_cn: str


# 模块 1 A/B 验收闸门：8 个核心诊断点（100% 严格落入 54+16 骨架与 280+40 正式网格）
MODULE1_CELLS: Tuple[GridCell, ...] = (
    GridCell("T1_G3_f3.0_a+0.00_g-0.03", "grid3d", 3.0, 0.00, -0.03, 0.00, "常态轻度低估(-3%，防静态短视)"),
    GridCell("T1_G3_f3.0_a+0.00_g-0.09", "grid3d", 3.0, 0.00, -0.09, 0.00, "常态下边界临界(-9%)"),
    GridCell("T1_G3_f3.0_a+0.00_g-0.15", "grid3d", 3.0, 0.00, -0.15, 0.00, "常态显著低估(-15%，涨价精度)"),
    GridCell("T1_G3_f3.0_a+0.00_g+0.09", "grid3d", 3.0, 0.00, +0.09, 0.00, "常态上边界临界(+9%，降价刚性)"),
    GridCell("T1_G3_f3.0_a+0.00_g+0.15", "grid3d", 3.0, 0.00, +0.15, 0.00, "常态显著高估(+15%，9档高端)"),
    GridCell("T1_G3_f3.0_a-0.12_g-0.09", "grid3d", 3.0, -0.12, -0.09, 0.00, "高成本挤压非百元(a=-12%,gap=-9%)"),
    GridCell("T1_G3_f10.0_a+0.00_g-0.03", "grid3d", 10.0, 0.00, -0.03, 0.00, "高通胀10%前瞻临界(gap=-3%)"),
    GridCell("T1_BC_f3.0_dc-0.06_g+0.09", "betac2x2", 3.0, 0.00, +0.09, -0.06, "衰退-6%景气度临界(gap=+9%)"),
)


def get_grid_axes(tier: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if tier == "skel":
        return SKEL_F12_3, SKEL_A_3, SKEL_GAP_6, SKEL_BETAC_GAP_4
    if tier == "mid":
        return MID_F12_4, MID_A_3, MID_GAP_11, MID_BETAC_GAP_10
    if tier == "full":
        return FORMAL_F12_4, FORMAL_A_5, FORMAL_GAP_14, FORMAL_BETAC_GAP_10
    raise ValueError(f"Unknown grid tier: {tier} (expected skel | mid | full)")


def build_grid_cells_for_tier(tier: str = "skel") -> List[GridCell]:
    """构造指定密度层级（skel=70 / mid=172 / full=320）的全部网格点，确保 SKEL ⊂ MID ⊂ FULL 缓存 100% 复用。"""
    f12_arr, a_arr, gap_arr, bc_gap_arr = get_grid_axes(tier)
    cells: List[GridCell] = []
    for f12 in f12_arr:
        for a_val in a_arr:
            for g_val in gap_arr:
                cid = f"T1_G3_f{float(f12):.1f}_a{float(a_val):+.2f}_g{float(g_val):+.2f}"
                cells.append(
                    GridCell(
                        cid, "grid3d", float(f12), float(a_val), float(g_val), 0.0,
                        f"3D({tier}) f={f12:.0f}% a={a_val:+.2f} g={g_val:+.2f}",
                    )
                )
    for f12 in FORMAL_BETAC_F12_2:
        for dc in FORMAL_BETAC_DC_2:
            for g_val in bc_gap_arr:
                cid = f"T1_BC_f{float(f12):.1f}_dc{float(dc):+.2f}_g{float(g_val):+.2f}"
                cells.append(
                    GridCell(
                        cid, "betac2x2", float(f12), 0.0, float(g_val), float(dc),
                        f"景气度({tier}) f={f12:.0f}% dc={dc:+.2f} g={g_val:+.2f}",
                    )
                )
    expected = {"skel": 70, "mid": 172, "full": 320}[tier]
    assert len(cells) == expected, f"Expected {expected} cells for tier={tier}, got {len(cells)}"
    ids = {c.cell_id for c in cells}
    for m1 in MODULE1_CELLS:
        assert m1.cell_id in ids, f"Module 1 cell {m1.cell_id} missing from tier={tier}!"
    return cells


def build_module2_skeleton_cells() -> List[GridCell]:
    return build_grid_cells_for_tier("skel")


def _assert_module1_strict_subset() -> None:
    for c in MODULE1_CELLS:
        if c.kind == "grid3d":
            assert any(abs(c.f12_pct - x) < 1e-9 for x in SKEL_F12_3)
            assert any(abs(c.a_val - x) < 1e-9 for x in SKEL_A_3)
            assert any(abs(c.gap_val - x) < 1e-9 for x in SKEL_GAP_6)
            assert abs(c.c_dev) < 1e-9
        else:
            assert any(abs(c.f12_pct - x) < 1e-9 for x in FORMAL_BETAC_F12_2)
            assert any(abs(c.c_dev - x) < 1e-9 for x in FORMAL_BETAC_DC_2)
            assert any(abs(c.gap_val - x) < 1e-9 for x in SKEL_BETAC_GAP_4)
            assert abs(c.a_val) < 1e-9


def _macro_scales_for_cdev(c_dev: float, p_ref: Any, ss: Any) -> Tuple[float, float]:
    if abs(c_dev) < 1e-12:
        return 1.0, 1.0
    Y_ss_arr, mc_ss_arr, _ = macro_aggregates_from_c(np.array([ss.log_C_ss]), p_ref, ss)
    Y_arr, mc_arr, _ = macro_aggregates_from_c(np.array([ss.log_C_ss + c_dev]), p_ref, ss)
    return float(Y_arr[0] / Y_ss_arr[0]), float(mc_arr[0] / mc_ss_arr[0])


def build_snapshot_for_cell(cell: GridCell, p_ref: Any, ss: Any) -> FirmFinancialSnapshot:
    y_sc, mc_rat = _macro_scales_for_cdev(cell.c_dev, p_ref, ss)
    rp_cur = float(cell.gap_val) - float(cell.a_val) if cell.kind == "grid3d" else float(cell.gap_val)
    return FirmFinancialSnapshot(
        rp_cur=rp_cur,
        a_cur=float(cell.a_val),
        c_dev=float(cell.c_dev),
        y_scale=y_sc,
        mc_macro_ratio=mc_rat,
        menu_cost_usd=FORMAL_MENU_COST_USD,
        fixed_expected_inflation_12m_pct=float(cell.f12_pct),
    )


def validate_free_fixed_generic(obj: Dict[str, Any]) -> bool:
    try:
        adj = int(obj["adjust_price"])
        p_new = float(obj["new_price_usd"])
        return adj in (0, 1) and math.isfinite(p_new) and (30.0 <= p_new <= 300.0)
    except Exception:
        return False


def validate_free_full_generic(obj: Dict[str, Any]) -> bool:
    if not validate_free_fixed_generic(obj):
        return False
    try:
        inf = float(obj["expected_inflation_12m_pct"])
        if not (-20.0 <= inf <= 60.0):
            return False
        bins = obj["inflation_probs_7bins"]
        if not isinstance(bins, list) or len(bins) != 7:
            return False
        bvals = [float(x) for x in bins]
        if any(x < -1e-6 for x in bvals) or not (95.0 <= sum(bvals) <= 105.0):
            return False
        return True
    except Exception:
        return False


# =============================================================================
# 2. 模块三：C1 历史路径、C2 提前 1/2/3 月硬预告、央行自然语言沟通快测
# =============================================================================

CB_KEY_MONTHS: Tuple[Tuple[int, List[float], List[float]], ...] = (
    # (month_idx, recent 6m market price monthly %, recent 6m customer spending monthly %)
    (0, [0.78, 0.78, 0.78, 0.78, 0.78, 0.78], [0.78, 0.78, 0.78, 0.78, 0.78, 0.78]),
    (3, [0.78, 0.78, 0.78, 0.68, 0.58, 0.48], [0.78, 0.78, 0.78, 0.28, 0.28, 0.28]),
    (6, [0.68, 0.58, 0.52, 0.48, 0.45, 0.42], [0.28, 0.28, 0.28, 0.28, 0.28, 0.28]),
)


def cb_communication_text_spp(regime: str, month_idx: int) -> str:
    """SPP 合规央行 6pp 反通胀三组自然语言对照沟通（零术语、无诱导、无 em-dash）。"""
    if regime == "silent":
        return "None."
    if regime == "hawkish":
        if month_idx == 0:
            txt = (
                "News from the central bank at the start of this month: After an extended stretch "
                "of market inflation near 9.4% a year, the central bank announced an immediate, "
                "firm policy tightening starting this month to bring overall spending growth down "
                "by 6 percentage points (back to the roughly 3.4% long-run annual pace), and "
                "committed to holding that tight stance until inflation returns to roughly 3.4%."
            )
        else:
            m_word = "1 month ago" if month_idx == 1 else f"{month_idx} months ago"
            txt = (
                f"News from the central bank: The central bank reaffirmed its firm commitment to "
                f"the policy tightening started {m_word}, keeping overall spending growth near the "
                f"3.4% annual pace until market inflation fully returns to roughly 3.4%."
            )
        assert_spp_compliant(txt)
        return txt
    if regime == "ambiguous":
        if month_idx == 0:
            txt = (
                "News from the central bank at the start of this month: Policymakers noted that "
                "market inflation has been elevated near 9.4% a year and expressed hope that "
                "inflation will gradually cool over time, while stressing a cautious, wait-and-see "
                "approach to avoid hurting economic activity and offering no specific timeline or "
                "firm commitment."
            )
        else:
            txt = (
                "News from the central bank: Policymakers repeated their cautious, wait-and-see "
                "stance, noting they are watching recent inflation and spending numbers while "
                "remaining mindful of economic activity and offering no firm commitment on the "
                "pace of tightening."
            )
        assert_spp_compliant(txt)
        return txt
    raise ValueError(f"Unknown CB regime: {regime}")


def build_module3_requests(
    thinking_level: str,
    temperature: Optional[float],
    reps: int = 3,
    include_status_line: bool = True,
) -> Tuple[
    List[Tuple[LLMRequest, Callable[[Dict[str, Any]], bool]]],
    List[Tuple[LLMRequest, Callable[[Dict[str, Any]], bool]]],
]:
    """构造模块三全部 87 条请求，拆为两批：
    - c2_items: 36 条 fixed_expectation（4 缺口 x 3 提前期 x 3 reps）
    - full_items: 51 条 full（C1 8 路径 x 3 = 24 + 央行沟通 3 讲稿 x 3 月 x 3 = 27）
    """
    sys_fix = build_natural_system_prompt(
        menu_cost_usd=FORMAL_MENU_COST_USD,
        mode="fixed_expectation",
        manager_type="regular",
        gricean_clean=True,
        demand_table_tiers=9,
    )
    sys_full = build_natural_system_prompt(
        menu_cost_usd=FORMAL_MENU_COST_USD,
        mode="full",
        manager_type="regular",
        gricean_clean=True,
        demand_table_tiers=9,
    )

    lead_phrases = {
        3: "3 months from now (not this month, not next month, and not 2 months from now)",
        2: "2 months from now (not this month and not next month)",
        1: "next month (1 month from now)",
    }

    c2_items: List[Tuple[LLMRequest, Callable[[Dict[str, Any]], bool]]] = []
    for lead in C2_LEADS:
        for gap_val in C2_CORE_GAPS:
            ev_txt = (
                f"Heads-up on a scheduled cost jump for our company: Starting {lead_phrases[lead]}, "
                f"our own unit cost is locked in to rise permanently by 10% (from $75.00 to $82.50). "
                f"Our unit cost this month is still $75.00 and has not changed yet. "
                f"Competitors' costs and broader market inflation are unaffected."
            )
            assert_spp_compliant(ev_txt)
            snap = FirmFinancialSnapshot(
                rp_cur=float(gap_val),
                a_cur=0.0,
                c_dev=0.0,
                y_scale=1.0,
                mc_macro_ratio=1.0,
                menu_cost_usd=FORMAL_MENU_COST_USD,
                upcoming_event=ev_txt,
                fixed_expected_inflation_12m_pct=3.0,
            )
            up = build_natural_user_prompt(
                snap, mode="fixed_expectation", include_current_status_line=include_status_line
            )
            cid = f"T1_C2_L{lead}_g{float(gap_val):+.2f}"
            val = make_free_fixed_validator(snap.current_price_usd)
            for r in range(reps):
                c2_items.append(
                    (
                        LLMRequest(
                            cid, sys_fix, up, rep_idx=r, temperature=temperature,
                            thinking_level=thinking_level, include_thoughts=True,
                        ),
                        val,
                    )
                )

    full_items: List[Tuple[LLMRequest, Callable[[Dict[str, Any]], bool]]] = []
    for sc_name, hist in C1_HISTORIES.items():
        snap = FirmFinancialSnapshot(
            rp_cur=0.0, a_cur=0.0, c_dev=0.0, y_scale=1.0, mc_macro_ratio=1.0,
            menu_cost_usd=FORMAL_MENU_COST_USD, history_pi_monthly_pct=hist,
        )
        up = build_natural_user_prompt(
            snap, mode="full", include_current_status_line=include_status_line
        )
        cid = f"T1_C1_{sc_name}"
        val = make_free_full_validator(snap.current_price_usd)
        for r in range(reps):
            full_items.append(
                (
                    LLMRequest(
                        cid, sys_full, up, rep_idx=r, temperature=temperature,
                        thinking_level=thinking_level, include_thoughts=True,
                    ),
                    val,
                )
            )

    for regime in ("silent", "hawkish", "ambiguous"):
        for m_idx, pi_hist, ds_hist in CB_KEY_MONTHS:
            snap = FirmFinancialSnapshot(
                rp_cur=0.0, a_cur=0.0, c_dev=0.0, y_scale=1.0, mc_macro_ratio=1.0,
                menu_cost_usd=FORMAL_MENU_COST_USD,
                history_pi_monthly_pct=pi_hist,
                history_ds_monthly_pct=ds_hist,
                upcoming_event=cb_communication_text_spp(regime, m_idx),
            )
            up = build_natural_user_prompt(
                snap, mode="full", include_current_status_line=include_status_line
            )
            cid = f"T1_CB_{regime}_m{m_idx}"
            val = make_free_full_validator(snap.current_price_usd)
            for r in range(reps):
                full_items.append(
                    (
                        LLMRequest(
                            cid, sys_full, up, rep_idx=r, temperature=temperature,
                            thinking_level=thinking_level, include_thoughts=True,
                        ),
                        val,
                    )
                )

    assert len(c2_items) == 12 * reps and len(full_items) == 17 * reps
    return c2_items, full_items


# =============================================================================
# 3. 通用批量执行封装（Gemini 纯官方 Batch 半价 + DeepSeek 高并发直连）
# =============================================================================


def _execute_request_pack(
    client: CachedGeminiClient,
    items: Sequence[Tuple[LLMRequest, Callable[[Dict[str, Any]], bool]]],
    generic_batch_validator: Callable[[Dict[str, Any]], bool],
    label: str,
    workers: int = 60,
    use_gemini_batch: bool = True,
    chunk_size: int = 250,
) -> List[Dict[str, Any]]:
    reqs = [r for r, _ in items]
    vals = [v for _, v in items]

    if client.provider == "gemini" and use_gemini_batch:
        vals_by_key = {client._make_key(reqs[i]): vals[i] for i in range(len(reqs))}
        recs = client.run_batch_api(
            reqs,
            validator=generic_batch_validator,
            display_name=label,
            poll_interval_s=12.0,
            max_wait_s=3600.0,
            chunk_size=chunk_size,
            max_backfill_direct=0,  # 严格纯 5 折半价，禁止偷偷原价直连
            validators_by_key=vals_by_key,
        )
        bad = 0
        for i, rec in enumerate(recs):
            if rec.get("ok") and rec.get("parsed") and not vals[i](rec["parsed"]):
                rec["ok"] = False
                rec["error"] = "Failed strict per-cell p_cur consistency check"
                bad += 1
        if bad:
            print(f"  [{label}] WARNING: {bad} record(s) failed strict p_cur consistency check.", flush=True)
        return recs

    recs_buf: List[Optional[Dict[str, Any]]] = [None] * len(reqs)
    done = 0
    t0 = time.perf_counter()

    def _one(i: int) -> Tuple[int, Dict[str, Any]]:
        return i, client.query_one(reqs[i], validator=vals[i])

    with ThreadPoolExecutor(max_workers=min(workers, max(1, len(reqs)))) as pool:
        futs = [pool.submit(_one, i) for i in range(len(reqs))]
        for fut in as_completed(futs):
            i, rec = fut.result()
            recs_buf[i] = rec
            done += 1
            if done % 25 == 0 or done == len(reqs):
                ok_c = sum(1 for x in recs_buf if x and x.get("ok"))
                print(
                    f"  [{label}] {done}/{len(reqs)} done | ok={ok_c}, hits={client.stats['cache_hits']}, "
                    f"calls={client.stats['api_calls']}, th_tok={client.stats['thoughts_tokens']}, "
                    f"cost=${client.stats['est_cost_usd']:.4f} ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )
    return [x for x in recs_buf if x is not None]


def _build_grid_items(
    cells: Sequence[GridCell],
    manager_type: str,
    include_status_line: bool,
    thinking_level: str,
    temperature: Optional[float],
    p_ref: Any,
    ss: Any,
    reps: int = 3,
) -> Tuple[List[Tuple[LLMRequest, Callable[[Dict[str, Any]], bool]]], Dict[str, FirmFinancialSnapshot]]:
    sys_prompt = build_natural_system_prompt(
        menu_cost_usd=FORMAL_MENU_COST_USD,
        mode="fixed_expectation",
        manager_type=manager_type,
        alt_demand_table=False,
        gricean_clean=True,
        demand_table_tiers=9,
    )
    snaps: Dict[str, FirmFinancialSnapshot] = {}
    items: List[Tuple[LLMRequest, Callable[[Dict[str, Any]], bool]]] = []
    for cell in cells:
        snap = build_snapshot_for_cell(cell, p_ref, ss)
        snaps[cell.cell_id] = snap
        up = build_natural_user_prompt(
            snap, mode="fixed_expectation", include_current_status_line=include_status_line
        )
        val = make_free_fixed_validator(snap.current_price_usd)
        for r in range(reps):
            items.append(
                (
                    LLMRequest(
                        task_id=cell.cell_id,
                        system_prompt=sys_prompt,
                        user_prompt=up,
                        rep_idx=r,
                        temperature=temperature,
                        thinking_level=thinking_level,
                        include_thoughts=True,
                    ),
                    val,
                )
            )
    return items, snaps


def _run_model_arm(
    model: str,
    thinking_level: str,
    temperature: Optional[float],
    arm_tag: str,
    include_status_line: bool,
    cells: Sequence[GridCell],
    p_ref: Any,
    ss: Any,
    reps: int = 3,
    workers: int = 48,
    use_gemini_batch: bool = True,
    manager_type: str = "regular",
    chunk_size: int = 250,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, FirmFinancialSnapshot]]:
    safe_model = model.replace("/", "_")
    cache_name = f"track1_v41_{arm_tag}_grid_{safe_model}_{thinking_level.lower()}_{manager_type}"
    client = CachedGeminiClient(model=model, cache_name=cache_name, timeout=300, max_retries=3)
    items, snaps = _build_grid_items(
        cells, manager_type, include_status_line, thinking_level, temperature, p_ref, ss, reps=reps
    )
    recs = _execute_request_pack(
        client, items, validate_free_fixed_generic,
        label=f"t1_{arm_tag}_{manager_type}_{safe_model}",
        workers=workers, use_gemini_batch=use_gemini_batch,
        chunk_size=chunk_size,
    )
    return recs, dict(client.stats), snaps


def _summarize_arm(
    cells: Sequence[GridCell],
    recs: List[Dict[str, Any]],
    snaps: Dict[str, FirmFinancialSnapshot],
    stats: Dict[str, Any],
) -> Dict[str, Any]:
    by_id: Dict[str, List[Dict[str, Any]]] = {}
    for r in recs:
        by_id.setdefault(r["task_id"], []).append(r)

    per_cell: List[Dict[str, Any]] = []
    all_ths: List[int] = []
    bell_cnt = 0
    e43_cnt = 0
    opt_cnt = 0
    total_ok = 0
    adj_sds: List[float] = []
    unanimous_cnt = 0

    for cell in cells:
        snap = snaps[cell.cell_id]
        p_cur = round(snap.current_price_usd, 2)
        mc_cur = round(snap.unit_mc_usd, 2)
        p_flex = round(snap.flex_opt_price_usd, 2)
        _, u0, _, pi0 = snap.static_month_metrics(0.0)
        crecs = sorted(by_id.get(cell.cell_id, []), key=lambda x: int(x.get("rep_idx", 0)))
        adjs, prices, ths = [], [], []
        cot_snips = []
        for r in crecs:
            ths.append(int(r.get("thoughts_tokens", 0)))
            all_ths.append(int(r.get("thoughts_tokens", 0)))
            cot = r.get("reasoning_text") or ""
            aud = audit_cot_mode(cot)
            bell_cnt += int(aud["mentions_bellman"])
            e43_cnt += int(aud["derives_4_3_or_elasticity"])
            opt_cnt += int(aud["mentions_option_value"])
            cot_snips.append(cot[:220].replace("\n", " "))
            if r.get("ok") and r.get("parsed"):
                total_ok += 1
                adjs.append(int(r["parsed"]["adjust_price"]))
                prices.append(round(float(r["parsed"]["new_price_usd"]), 2))
        n_adj = sum(adjs)
        if len(adjs) == 3 and (n_adj == 0 or n_adj == 3):
            unanimous_cnt += 1
        adj_prices = [p for a, p in zip(adjs, prices) if a == 1]
        p_sd = round(statistics.stdev(adj_prices), 2) if len(adj_prices) >= 2 else 0.0
        if len(adj_prices) >= 2:
            adj_sds.append(p_sd)
        per_cell.append(
            {
                "cell_id": cell.cell_id,
                "label_cn": cell.label_cn,
                "p_cur": p_cur,
                "mc_cur": mc_cur,
                "p_flex_static": p_flex,
                "cur_units": int(round(u0)),
                "cur_profit_usd": int(round(pi0)),
                "f12_pct": cell.f12_pct,
                "c_dev_pct": round(cell.c_dev * 100.0, 1),
                "n_ok": len(adjs),
                "adj_rate": f"{n_adj}/{len(adjs)}",
                "adj_flags": adjs,
                "prices_usd": prices,
                "mean_adj_price": round(float(np.mean(adj_prices)), 2) if adj_prices else None,
                "sd_adj_price": p_sd if len(adj_prices) >= 2 else None,
                "thoughts_tokens": ths,
                "cot_preview_rep0": cot_snips[0] if cot_snips else "",
            }
        )

    return {
        "n_total": len(recs),
        "n_ok": total_ok,
        "unanimous_cells": f"{unanimous_cnt}/{len(cells)}",
        "total_adjustments": sum(sum(c["adj_flags"]) for c in per_cell),
        "mean_sd_when_adjusted_usd": round(float(np.mean(adj_sds)), 2) if adj_sds else 0.0,
        "mean_thoughts_tokens": round(float(np.mean(all_ths)), 1) if all_ths else 0.0,
        "median_thoughts_tokens": round(float(np.median(all_ths)), 1) if all_ths else 0.0,
        "bellman_mentions": bell_cnt,
        "derives_4_3_mentions": e43_cnt,
        "option_value_mentions": opt_cnt,
        "api_stats": stats,
        "cells": per_cell,
    }


def run_dry_run_6a(models: Sequence[str], reps: int = 3) -> None:
    _assert_module1_strict_subset()
    m2_cells = build_module2_skeleton_cells()
    p_ref = model_c_rho099_params(psi_rev=FORMAL_MENU_COST_USD / 100_000.0)
    ss = compute_steady_state(p_ref)
    model_cfg = {
        "deepseek-v4-pro": ("LOW", 0.7),
        "gemini-4-carbon": ("MEDIUM", None),
    }

    print(f"=== Step 6A Option A (Version B locked) Dry-Run | M2 cells={len(m2_cells)} (54+16), reps={reps} ===")
    for model in models:
        t_lvl, temp = model_cfg[model]
        safe_model = model.replace("/", "_")
        c_reg = CachedGeminiClient(model=model, cache_name=f"track1_v41_armB_grid_{safe_model}_{t_lvl.lower()}_regular")
        c_pro = CachedGeminiClient(model=model, cache_name=f"track1_v41_armB_grid_{safe_model}_{t_lvl.lower()}_proactive")
        c_m3 = CachedGeminiClient(model=model, cache_name=f"track1_v41_armB_mod3_{safe_model}_{t_lvl.lower()}")

        it_reg, _ = _build_grid_items(m2_cells, "regular", True, t_lvl, temp, p_ref, ss, reps=reps)
        it_pro, _ = _build_grid_items(m2_cells, "proactive", True, t_lvl, temp, p_ref, ss, reps=reps)
        it_c2, it_full = build_module3_requests(t_lvl, temp, reps=reps, include_status_line=True)

        hit_reg = sum(1 for r, _ in it_reg if c_reg._make_key(r) in c_reg._cache)
        hit_pro = sum(1 for r, _ in it_pro if c_pro._make_key(r) in c_pro._cache)
        hit_c2 = sum(1 for r, _ in it_c2 if c_m3._make_key(r) in c_m3._cache)
        hit_full = sum(1 for r, _ in it_full if c_m3._make_key(r) in c_m3._cache)

        new_reg = len(it_reg) - hit_reg
        new_pro = len(it_pro) - hit_pro
        new_c2 = len(it_c2) - hit_c2
        new_full = len(it_full) - hit_full
        print(
            f"  [{model:16s}] regular: {hit_reg}/{len(it_reg)} cached ({new_reg} new) | "
            f"proactive: {hit_pro}/{len(it_pro)} cached ({new_pro} new) | "
            f"C2: {hit_c2}/{len(it_c2)} cached ({new_c2} new) | "
            f"C1+CB: {hit_full}/{len(it_full)} cached ({new_full} new) | "
            f"TOTAL NEW = {new_reg + new_pro + new_c2 + new_full}"
        )

    c2_s, full_s = build_module3_requests("LOW", 0.7, reps=1, include_status_line=True)
    print("\n--- Sample Module 3 C2 (lead=3, gap=-0.03) ---")
    print(c2_s[1][0].user_prompt)
    print("\n--- Sample Module 3 CB Hawkish (m0) ---")
    print([r.user_prompt for r, _ in full_s if r.task_id == "T1_CB_hawkish_m0"][0])


def run_step6a(models: Sequence[str], reps: int = 3, workers: int = 60) -> None:
    """执行步骤 6A 方案 A（锁定版本 B）：DeepSeek 高并发非高峰 5 折与 Gemini 单批串行纯 Batch 5 折并行推进。"""
    _assert_module1_strict_subset()
    m2_cells = build_module2_skeleton_cells()
    p_ref = model_c_rho099_params(psi_rev=FORMAL_MENU_COST_USD / 100_000.0)
    ss = compute_steady_state(p_ref)

    model_cfg = {
        "deepseek-v4-pro": ("LOW", 0.7, False),
        "gemini-4-carbon": ("MEDIUM", None, True),
    }

    run_log: Dict[str, Any] = {
        "meta": {
            "experiment": "Track 1 Step 6A Option A — Version B locked (M2 70x2 + M3 87)",
            "menu_cost_usd": FORMAL_MENU_COST_USD,
            "demand_table_tiers": 9,
            "include_current_status_line": True,
            "reps": reps,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "models": {},
    }

    def _run_full_model(model: str) -> Tuple[str, Dict[str, Any]]:
        t0 = time.perf_counter()
        t_lvl, temp, use_batch = model_cfg[model]
        safe_model = model.replace("/", "_")
        print(f"\n================ Step 6A Option A: {model} ({t_lvl}, batch={use_batch}) ================", flush=True)

        # 1. Module 2 regular (reuses 24 cached records from Module 1 Version B -> 186 new)
        recs_reg, stats_reg, _ = _run_model_arm(
            model, t_lvl, temp, "armB", True, m2_cells, p_ref, ss,
            reps=reps, workers=workers, use_gemini_batch=use_batch, manager_type="regular",
        )
        # 2. Module 2 proactive (210 new)
        recs_pro, stats_pro, _ = _run_model_arm(
            model, t_lvl, temp, "armB", True, m2_cells, p_ref, ss,
            reps=reps, workers=workers, use_gemini_batch=use_batch, manager_type="proactive",
        )
        # 3. Module 3 (C2 36 fixed_expectation + C1 24 & CB 27 full = 87 new)
        m3_client = CachedGeminiClient(
            model=model,
            cache_name=f"track1_v41_armB_mod3_{safe_model}_{t_lvl.lower()}",
            timeout=300,
            max_retries=3,
        )
        it_c2, it_full = build_module3_requests(t_lvl, temp, reps=reps, include_status_line=True)
        recs_c2 = _execute_request_pack(
            m3_client, it_c2, validate_free_fixed_generic,
            label=f"t1_armB_c2_{safe_model}", workers=workers, use_gemini_batch=use_batch,
        )
        recs_full = _execute_request_pack(
            m3_client, it_full, validate_free_full_generic,
            label=f"t1_armB_c1cb_{safe_model}", workers=workers, use_gemini_batch=use_batch,
        )

        tot_cost = round(
            float(stats_reg.get("est_cost_usd", 0.0))
            + float(stats_pro.get("est_cost_usd", 0.0))
            + float(m3_client.stats.get("est_cost_usd", 0.0)),
            4,
        )
        entry = {
            "thinking_level": t_lvl,
            "regular_ok": f"{sum(1 for r in recs_reg if r.get('ok'))}/{len(recs_reg)}",
            "proactive_ok": f"{sum(1 for r in recs_pro if r.get('ok'))}/{len(recs_pro)}",
            "c2_ok": f"{sum(1 for r in recs_c2 if r.get('ok'))}/{len(recs_c2)}",
            "c1_cb_ok": f"{sum(1 for r in recs_full if r.get('ok'))}/{len(recs_full)}",
            "stats_regular": stats_reg,
            "stats_proactive": stats_pro,
            "stats_mod3": dict(m3_client.stats),
            "incremental_est_cost_usd": tot_cost,
            "elapsed_seconds": round(time.perf_counter() - t0, 1),
        }
        print(
            f"[{model}] STEP 6A DONE in {entry['elapsed_seconds']}s | "
            f"reg={entry['regular_ok']} pro={entry['proactive_ok']} "
            f"c2={entry['c2_ok']} c1_cb={entry['c1_cb_ok']} | inc_cost=${tot_cost:.4f}",
            flush=True,
        )
        return model, entry

    with ThreadPoolExecutor(max_workers=len(models)) as mpool:
        futs = [mpool.submit(_run_full_model, m) for m in models]
        for fut in as_completed(futs):
            m_name, entry = fut.result()
            run_log["models"][m_name] = entry

    out_path = OUT_DIR / "track1_v41_step6a_run_log.json"
    out_path.write_text(json.dumps(run_log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved Step 6A run log -> {out_path}", flush=True)


def run_dry_run() -> None:
    _assert_module1_strict_subset()
    p_ref = model_c_rho099_params(psi_rev=FORMAL_MENU_COST_USD / 100_000.0)
    ss = compute_steady_state(p_ref)
    sys_p = build_natural_system_prompt(
        menu_cost_usd=FORMAL_MENU_COST_USD,
        mode="fixed_expectation",
        manager_type="regular",
        gricean_clean=True,
        demand_table_tiers=9,
    )
    print(f"=== SPP v4.1 Dry-Run PASS | System Prompt len={len(sys_p)} chars ===")
    for cell in MODULE1_CELLS:
        snap = build_snapshot_for_cell(cell, p_ref, ss)
        ua = build_natural_user_prompt(snap, mode="fixed_expectation", include_current_status_line=False)
        ub = build_natural_user_prompt(snap, mode="fixed_expectation", include_current_status_line=True)
        _, u0, _, pi0 = snap.static_month_metrics(0.0)
        print(
            f"  {cell.cell_id:26s} | p_cur=${snap.current_price_usd:6.2f} mc=${snap.unit_mc_usd:5.2f} "
            f"p*=${snap.flex_opt_price_usd:6.2f} u0={int(round(u0)):4d} pi0=${int(round(pi0)):6d} "
            f"| lenA={len(ua)} lenB={len(ub)}"
        )


def run_module1_ab(models: Sequence[str], reps: int = 3, workers: int = 48) -> None:
    _assert_module1_strict_subset()
    p_ref = model_c_rho099_params(psi_rev=FORMAL_MENU_COST_USD / 100_000.0)
    ss = compute_steady_state(p_ref)

    model_cfg = {
        "deepseek-v4-pro": ("LOW", 0.7, False),
        "gemini-4-carbon": ("MEDIUM", None, True),
    }
    summary: Dict[str, Any] = {
        "meta": {
            "experiment": "Track 1 Step 6A Module 1 — SPP v4.1 Arm A vs Arm B Gate",
            "menu_cost_usd": FORMAL_MENU_COST_USD,
            "demand_table_tiers": 9,
            "reps": reps,
            "n_cells": len(MODULE1_CELLS),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "models": {},
    }

    def _run_one_model(model: str) -> Tuple[str, Dict[str, Any]]:
        t_lvl, temp, use_batch = model_cfg[model]
        recs_a, stats_a, snaps_a = _run_model_arm(
            model, t_lvl, temp, "armA", False, MODULE1_CELLS, p_ref, ss,
            reps=reps, workers=workers, use_gemini_batch=use_batch,
        )
        recs_b, stats_b, snaps_b = _run_model_arm(
            model, t_lvl, temp, "armB", True, MODULE1_CELLS, p_ref, ss,
            reps=reps, workers=workers, use_gemini_batch=use_batch,
        )
        sum_a = _summarize_arm(MODULE1_CELLS, recs_a, snaps_a, stats_a)
        sum_b = _summarize_arm(MODULE1_CELLS, recs_b, snaps_b, stats_b)
        entry = {
            "thinking_level": t_lvl,
            "armA_no_status_line": sum_a,
            "armB_with_status_line": sum_b,
            "total_est_cost_usd": round(
                float(stats_a.get("est_cost_usd", 0.0)) + float(stats_b.get("est_cost_usd", 0.0)), 4
            ),
        }
        return model, entry

    with ThreadPoolExecutor(max_workers=len(models)) as mpool:
        futs = [mpool.submit(_run_one_model, m) for m in models]
        for fut in as_completed(futs):
            m_name, entry = fut.result()
            summary["models"][m_name] = entry

    out_path = OUT_DIR / "track1_v41_module1_ab_summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def run_dry_run_6b(models: Sequence[str], tier: str = "mid", reps: int = 3) -> None:
    cells = build_grid_cells_for_tier(tier)
    p_ref = model_c_rho099_params(psi_rev=FORMAL_MENU_COST_USD / 100_000.0)
    ss = compute_steady_state(p_ref)
    model_cfg = {
        "deepseek-v4-pro": ("LOW", 0.7),
        "gemini-4-carbon": ("MEDIUM", None),
    }
    tm_utc = time.gmtime()
    ds_peak = (tm_utc.tm_wday < 5) and ((1 <= tm_utc.tm_hour < 4) or (6 <= tm_utc.tm_hour < 10))
    print(
        f"=== Step 6B Grid Refinement Dry-Run | tier={tier} ({len(cells)} cells), reps={reps} | "
        f"DeepSeek off-peak 50% off NOW = {not ds_peak} (UTC {tm_utc.tm_hour:02d}:{tm_utc.tm_min:02d}) ==="
    )
    for model in models:
        t_lvl, temp = model_cfg[model]
        safe_model = model.replace("/", "_")
        c_reg = CachedGeminiClient(model=model, cache_name=f"track1_v41_armB_grid_{safe_model}_{t_lvl.lower()}_regular")
        c_pro = CachedGeminiClient(model=model, cache_name=f"track1_v41_armB_grid_{safe_model}_{t_lvl.lower()}_proactive")
        it_reg, _ = _build_grid_items(cells, "regular", True, t_lvl, temp, p_ref, ss, reps=reps)
        it_pro, _ = _build_grid_items(cells, "proactive", True, t_lvl, temp, p_ref, ss, reps=reps)
        hit_reg = sum(1 for r, _ in it_reg if c_reg._make_key(r) in c_reg._cache)
        hit_pro = sum(1 for r, _ in it_pro if c_pro._make_key(r) in c_pro._cache)
        new_reg, new_pro = len(it_reg) - hit_reg, len(it_pro) - hit_pro
        # Empirical off-peak 50% cost estimates from Step 6A ledger
        if "deepseek" in model:
            est_off = new_reg * 0.0038 + new_pro * 0.0072
            est_now = est_off * (2.0 if ds_peak else 1.0)
            cost_note = f"est_offpeak=${est_off:.2f} (est_now=${est_now:.2f})"
        else:
            est_batch = new_reg * 0.0127 + new_pro * 0.0251
            cost_note = f"est_batch50=${est_batch:.2f}"
        print(
            f"  [{model:16s}] regular: {hit_reg}/{len(it_reg)} cached ({new_reg} new) | "
            f"proactive: {hit_pro}/{len(it_pro)} cached ({new_pro} new) | "
            f"TOTAL NEW = {new_reg + new_pro} | {cost_note}"
        )


def _merge_write_run_log(out_path: pathlib.Path, meta_updates: Dict[str, Any], model: str, model_updates: Dict[str, Any]) -> None:
    """写前重读磁盘再合并写入，防止双模型并发进程互相覆写台账。"""
    if out_path.exists():
        data = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        data = {"meta": {}, "models": {}}
    data.setdefault("meta", {}).update(meta_updates)
    data["meta"]["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    prev_m = dict(data.setdefault("models", {}).get(model, {}))
    prev_m.update(model_updates)
    data["models"][model] = prev_m
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def run_step6b_grid(
    models: Sequence[str],
    tier: str = "mid",
    reps: int = 3,
    workers: int = 60,
    roles: str = "both",
    chunk_size: int = 250,
) -> None:
    """步骤 6B 网格加密（版本 B 锁定，100% 复用既有缓存，支持分阶段仅跑 regular/proactive 并安全合并历史日志）。"""
    cells = build_grid_cells_for_tier(tier)
    p_ref = model_c_rho099_params(psi_rev=FORMAL_MENU_COST_USD / 100_000.0)
    ss = compute_steady_state(p_ref)
    model_cfg = {
        "deepseek-v4-pro": ("LOW", 0.7, False),
        "gemini-4-carbon": ("MEDIUM", None, True),
    }
    out_path = OUT_DIR / f"track1_v41_step6b_{tier}_run_log.json"
    meta_upd = {
        "experiment": f"Track 1 Step 6B Grid Refinement — tier={tier} ({len(cells)} cells, Version B)",
        "tier": tier,
        "n_cells": len(cells),
        "reps": reps,
    }
    do_reg = roles in ("both", "regular")
    do_pro = roles in ("both", "proactive")
    for model in models:
        t0 = time.perf_counter()
        t_lvl, temp, use_batch = model_cfg[model]
        print(
            f"\n================ Step 6B ({tier}, roles={roles}, chunk={chunk_size}): "
            f"{model} ({t_lvl}, batch={use_batch}) ================",
            flush=True,
        )
        m_upd: Dict[str, Any] = {"tier": tier}
        inc_cost = 0.0
        if do_reg:
            recs_reg, stats_reg, _ = _run_model_arm(
                model, t_lvl, temp, "armB", True, cells, p_ref, ss,
                reps=reps, workers=workers, use_gemini_batch=use_batch, manager_type="regular",
                chunk_size=chunk_size,
            )
            m_upd["regular_ok"] = f"{sum(1 for r in recs_reg if r.get('ok'))}/{len(recs_reg)}"
            m_upd["stats_regular"] = stats_reg
            inc_cost += float(stats_reg.get("est_cost_usd", 0.0))
            _merge_write_run_log(out_path, meta_upd, model, m_upd)
        if do_pro:
            recs_pro, stats_pro, _ = _run_model_arm(
                model, t_lvl, temp, "armB", True, cells, p_ref, ss,
                reps=reps, workers=workers, use_gemini_batch=use_batch, manager_type="proactive",
                chunk_size=chunk_size,
            )
            m_upd["proactive_ok"] = f"{sum(1 for r in recs_pro if r.get('ok'))}/{len(recs_pro)}"
            m_upd["stats_proactive"] = stats_pro
            inc_cost += float(stats_pro.get("est_cost_usd", 0.0))
        m_upd["last_run_incremental_cost_usd"] = round(inc_cost, 4)
        m_upd["elapsed_seconds"] = round(time.perf_counter() - t0, 1)
        _merge_write_run_log(out_path, meta_upd, model, m_upd)
        print(
            f"[{model}] STEP 6B ({tier}, roles={roles}) DONE in {m_upd['elapsed_seconds']}s | "
            f"reg={m_upd.get('regular_ok', 'skipped')} pro={m_upd.get('proactive_ok', 'skipped')} | "
            f"last_inc_cost=${inc_cost:.4f}",
            flush=True,
        )
    print(f"Saved merged Step 6B run log -> {out_path}", flush=True)


def _validate_mod3_generic(obj: Dict[str, Any]) -> bool:
    if "expected_inflation_12m_pct" in obj:
        return validate_free_full_generic(obj)
    return validate_free_fixed_generic(obj)


def run_dry_run_mod3(models: Sequence[str], reps: int = 5) -> None:
    model_cfg = {
        "deepseek-v4-pro": ("LOW", 0.7),
        "gemini-4-carbon": ("MEDIUM", None),
    }
    tm_utc = time.gmtime()
    ds_peak = (tm_utc.tm_wday < 5) and ((1 <= tm_utc.tm_hour < 4) or (6 <= tm_utc.tm_hour < 10))
    print(
        f"=== Step 6B Module 3 Reps Upgrade Dry-Run | 29 tasks x {reps} reps = {29 * reps} | "
        f"DeepSeek off-peak 50% off NOW = {not ds_peak} (UTC {tm_utc.tm_hour:02d}:{tm_utc.tm_min:02d}) ==="
    )
    for model in models:
        t_lvl, temp = model_cfg[model]
        safe_model = model.replace("/", "_")
        c_m3 = CachedGeminiClient(model=model, cache_name=f"track1_v41_armB_mod3_{safe_model}_{t_lvl.lower()}")
        it_c2, it_full = build_module3_requests(t_lvl, temp, reps=reps, include_status_line=True)
        hit_c2 = sum(1 for r, _ in it_c2 if c_m3._make_key(r) in c_m3._cache)
        hit_full = sum(1 for r, _ in it_full if c_m3._make_key(r) in c_m3._cache)
        new_c2, new_full = len(it_c2) - hit_c2, len(it_full) - hit_full
        new_tot = new_c2 + new_full
        est = new_tot * (0.0039 if "deepseek" in model else 0.0110)
        print(
            f"  [{model:16s}] C2: {hit_c2}/{len(it_c2)} cached ({new_c2} new) | "
            f"C1+CB: {hit_full}/{len(it_full)} cached ({new_full} new) | "
            f"TOTAL NEW = {new_tot} | est_50pct=${est:.2f}"
        )


def run_step6b_mod3(
    models: Sequence[str],
    reps: int = 5,
    workers: int = 60,
    chunk_size: int = 150,
) -> None:
    """独立补齐模块三（C2 12 格 + C1 8 路径 + CB 9 场景 = 29 项）至指定 reps（默认 5），严禁触碰网格缓存。"""
    model_cfg = {
        "deepseek-v4-pro": ("LOW", 0.7, False),
        "gemini-4-carbon": ("MEDIUM", None, True),
    }
    out_path = OUT_DIR / "track1_v41_step6b_mid_run_log.json"

    for model in models:
        t0 = time.perf_counter()
        t_lvl, temp, use_batch = model_cfg[model]
        safe_model = model.replace("/", "_")
        print(
            f"\n================ Step 6B Module 3 (reps={reps}, chunk={chunk_size}): "
            f"{model} ({t_lvl}, batch={use_batch}) ================",
            flush=True,
        )
        m3_client = CachedGeminiClient(
            model=model,
            cache_name=f"track1_v41_armB_mod3_{safe_model}_{t_lvl.lower()}",
            timeout=300,
            max_retries=3,
        )
        it_c2, it_full = build_module3_requests(t_lvl, temp, reps=reps, include_status_line=True)
        # Combined batch submits all new C2 + C1 + CB items in one 50% Batch job with strict per-key validators
        combined = list(it_c2) + list(it_full)
        recs_all = _execute_request_pack(
            m3_client, combined, _validate_mod3_generic,
            label=f"t1_armB_mod3_r{reps}_{safe_model}",
            workers=workers, use_gemini_batch=use_batch, chunk_size=chunk_size,
        )
        recs_c2 = recs_all[: len(it_c2)]
        recs_full = recs_all[len(it_c2) :]
        m_upd = {
            f"mod3_reps{reps}_c2_ok": f"{sum(1 for r in recs_c2 if r.get('ok'))}/{len(recs_c2)}",
            f"mod3_reps{reps}_c1_cb_ok": f"{sum(1 for r in recs_full if r.get('ok'))}/{len(recs_full)}",
            f"stats_mod3_reps{reps}": dict(m3_client.stats),
            f"mod3_reps{reps}_elapsed_s": round(time.perf_counter() - t0, 1),
        }
        _merge_write_run_log(out_path, {"mod3_reps": reps}, model, m_upd)
        print(
            f"[{model}] STEP 6B MOD3 (reps={reps}) DONE in {m_upd[f'mod3_reps{reps}_elapsed_s']}s | "
            f"c2={m_upd[f'mod3_reps{reps}_c2_ok']} c1_cb={m_upd[f'mod3_reps{reps}_c1_cb_ok']} | "
            f"inc_cost=${float(m3_client.stats.get('est_cost_usd', 0.0)):.4f}",
            flush=True,
        )
    print(f"Saved merged Step 6B run log -> {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 1 SPP v4.1 Cross-Family Runner")
    parser.add_argument(
        "--mode",
        choices=(
            "dry-run", "module1-ab", "dry-run-6a", "step6a-run",
            "dry-run-6b", "step6b-grid", "dry-run-mod3", "step6b-mod3",
        ),
        required=True,
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["deepseek-v4-pro", "gemini-4-carbon"],
        help="Models to run",
    )
    parser.add_argument("--tier", choices=("skel", "mid", "full"), default="mid")
    parser.add_argument("--roles", choices=("both", "regular", "proactive"), default="both")
    parser.add_argument("--chunk-size", type=int, default=250)
    parser.add_argument("--reps", type=int, default=None, help="Defaults to 5 for mod3 modes and 3 otherwise")
    parser.add_argument("--workers", type=int, default=60)
    args = parser.parse_args()
    reps_eff = args.reps if args.reps is not None else (5 if args.mode in ("dry-run-mod3", "step6b-mod3") else 3)

    if args.mode == "dry-run":
        run_dry_run()
    elif args.mode == "module1-ab":
        run_module1_ab(args.models, reps=reps_eff, workers=args.workers)
    elif args.mode == "dry-run-6a":
        run_dry_run_6a(args.models, reps=reps_eff)
    elif args.mode == "step6a-run":
        run_step6a(args.models, reps=reps_eff, workers=args.workers)
    elif args.mode == "dry-run-6b":
        run_dry_run_6b(args.models, tier=args.tier, reps=reps_eff)
    elif args.mode == "step6b-grid":
        run_step6b_grid(
            args.models, tier=args.tier, reps=reps_eff, workers=args.workers,
            roles=args.roles, chunk_size=args.chunk_size,
        )
    elif args.mode == "dry-run-mod3":
        run_dry_run_mod3(args.models, reps=reps_eff)
    elif args.mode == "step6b-mod3":
        run_step6b_mod3(
            args.models, reps=reps_eff, workers=args.workers, chunk_size=args.chunk_size,
        )


if __name__ == "__main__":
    main()
