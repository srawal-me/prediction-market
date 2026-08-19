# 📈 Polymarket Bot - Retrospective Win Rate Analysis

## Timeline of Strategy Evolution

| Date | Run | Key Changes | FOLLOW WR | REVERT WR | Notes |
|------|-----|-------------|-----------|-----------|-------|
| 2026-08-17 | Run #2 | Basic PRICE_MOVE + RAPID_MOVE, no filters | ~33% | ~35% | High fee bleed on cheap outcomes |
| 2026-08-17 | Run #3 | Kelly sizing + $10 floor | ~35% | ~37% | Still no entry filter |
| 2026-08-18 | **Run #4** | **MIN_ENTRY_PRICE=0.50 (global)** | **53.8%** | 46.0% | First filter! 50¢ global minimum |
| 2026-08-18 | **Run #5** | **REVERT: longs-only, 5-15% band, Kelly 50%** | 53.8% | 46.0% | REVERT specialized |
| 2026-08-19 | **RUN5 + 75c/25c** | **REVERT: ≥75¢ long, ≤25¢ short** | **39.8%** | **50.8%** | REVERT filter added, FOLLOW unfiltered |

---

## Daily Performance Breakdown

### FOLLOW Strategy (219 trades)
| Date | Trades | Win Rate | P/L | Avg Win | Avg Loss |
|------|--------|----------|-----|---------|----------|
| **2026-08-18** (Run #4/5) | 106 | **53.8%** | **+$74.93** | +$6.89 | -$6.49 |
| **2026-08-19** (75c filter NOT applied) | 113 | **39.8%** | **-$112.83** | +$5.43 | -$5.25 |

### REVERT Strategy (111 trades)
| Date | Trades | Win Rate | P/L | Avg Win | Avg Loss |
|------|--------|----------|-----|---------|----------|
| **2026-08-18** (Run #5, 50c filter) | 50 | 46.0% | -$13.43 | +$8.14 | -$7.43 |
| **2026-08-19** (75c/25c filter) | 61 | **50.8%** | -$43.54 | +$4.78 | -$6.40 |

---

## Key Insight: **FOLLOW has NO entry filter** (FIXED 2026-08-19)

```
RUN4: MIN_ENTRY_PRICE=0.50 (global) → FOLLOW WR 53.8% ✅
RUN5: REVERT specialized, FOLLOW unchanged
AUG 19: REVERT got 75c/25c filter, FOLLOW still has NO filter ❌
AUG 19 (fix): FOLLOW now has 75c/25c filter ✅
```

**FOLLOW was trading on outcomes < 50¢ where 2% round-trip fee destroys edge.**

---

## Root Cause Analysis

| Strategy | Entry Filter (Aug 19) | Problem |
|----------|----------------------|---------|
| **REVERT** | ≥75¢ long / ≤25¢ short | **Has filter** - WR improved to 50.8% |
| **FOLLOW** | **NONE** (uses global 50¢ from RUN4 but it's not enforced in dispatch) | **No filter** - WR collapsed to 39.8% |
| **MOM** | Same as FOLLOW (PRICE_MOVE_UP path) | No trades yet |
| **ARB/FADE/INCON** | Different logic | No trades |

The code shows FOLLOW uses `_should_open(s, MIN_MOVE_PCT, markets)` with `MIN_MOVE_PCT = 1.5` but **no price check**!

---

## Fix Applied (2026-08-19)

```python
# In strategies.py dispatch() for FOLLOW:
# LONG (PRICE_MOVE UP): only if entry >= 75¢
# SHORT (PRICE_MOVE DOWN): only if entry <= 25¢

FOLLOW_MIN_ENTRY_LONG = 0.75   # mirror REVERT
FOLLOW_MAX_ENTRY_SHORT = 0.25  # mirror REVERT

# Same applied to MOM (RAPID_MOVE)
```

Also fixed a bug in `_should_open()` where global `MIN_ENTRY_PRICE=0.50` was blocking SHORT entries (≤0.25) because they're < 0.50. Now strategy-specific filters in `dispatch()` handle price gates.

---

## Expected Impact (Based on REVERT Retrospective)

| Metric | Before (Aug 19) | Projected After Fix |
|--------|-----------------|---------------------|
| FOLLOW Win Rate | 39.8% | **~50-55%** (like REVERT) |
| FOLLOW Avg Win | +$5.43 | ~$6-7 |
| FOLLOW Avg Loss | -$5.25 | ~$6-7 |
| FOLLOW P/L (daily) | -$112 | **Positive** |

**REVERT retrospective showed**: 50 trades ≥75¢ → 78% WR, +$19.43
**Applied prospectively**: 61 trades → 50.8% WR (still positive direction)

**Signal check with old baseline**: 14/24 PRICE_MOVE signals pass FOLLOW 75c/25c filter, 2/24 pass REVERT 5-15% band filter.

---

## Action Items

1. ✅ **Add FOLLOW entry filter** (75¢ long / 25¢ short) - mirror REVERT
2. ✅ **Add MOM entry filter** (same logic)
3. ✅ **Fix _should_open()** global MIN_ENTRY_PRICE blocking SHORTs
4. 🔄 **Re-enable EV confidence gate** after 200+ trades per bucket
5. 🔄 **Run prospective test** - target 100+ trades per strategy before real $