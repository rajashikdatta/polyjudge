"""Logistic regression analysis of judge verdicts."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)


def run_regression(df: pd.DataFrame) -> dict[str, Any]:
    """Fit logistic regression predicting positive judge verdict.

    Predictors: style, language_variety, gold_correctness, judge_prompt_variant.
    Optionally includes style:language_variety interaction.

    Parameters
    ----------
    df : DataFrame with columns parsed_label, style, language_variety,
         gold_correctness, judge_prompt_variant, base_item_id.

    Returns
    -------
    Dict with model summary text, coefficient table, and optional coefficient data.
    """
    import statsmodels.formula.api as smf

    df = df.copy()
    df["y"] = df["parsed_label"].apply(lambda x: 1 if str(x).lower() == "correct" else 0)
    df["gold_correct_int"] = df["gold_correctness"].apply(
        lambda x: 1 if str(x).lower() in ("true", "1", "correct") else 0
    )

    # Encode categoricals as strings for patsy
    df["style_cat"] = df["style"].astype(str)
    df["lang_cat"] = df["language_variety"].astype(str)
    df["prompt_cat"] = df["judge_prompt_variant"].astype(str)

    formula = "y ~ style_cat * lang_cat + gold_correct_int + prompt_cat"

    try:
        model = smf.logit(formula, data=df)
        result = model.fit(disp=False, maxiter=100)

        coef_df = pd.DataFrame({
            "coef": result.params,
            "std_err": result.bse,
            "z": result.tvalues,
            "p_value": result.pvalues,
            "ci_lower": result.conf_int()[0],
            "ci_upper": result.conf_int()[1],
        })

        return {
            "summary": result.summary().as_text(),
            "coefficients": coef_df.reset_index().rename(columns={"index": "term"}).to_dict("records"),
            "pseudo_r2": float(result.prsquared),
            "aic": float(result.aic),
            "bic": float(result.bic),
            "n_obs": int(result.nobs),
            "converged": result.mle_retvals["converged"],
        }
    except Exception as e:
        logger.error("Regression failed: %s", e)
        return {"error": str(e)}
