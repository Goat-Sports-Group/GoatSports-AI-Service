"""Đánh giá offline AI ghép trận trên các kèo mô phỏng có nhãn (``app.infrastructure.demo.matchmaking_simulation``).

    python -m scripts.eval_matchmaking

Nhãn: kèo thành công (diễn ra, không ai chấm ≤ 2 sao) hay thất bại (từ chối, hết hạn, hủy, chấm thấp), theo
``matchmaking_model.label``. Chia theo thời gian: 70% kèo sớm nhất để học, 30% kèo sau cùng để đo. So bốn cách xếp
hạng ứng viên: chọn ngẫu nhiên, chỉ theo khoảng cách, chỉ theo ELO, 7 tiêu chí trọng số viết tay và 7 tiêu chí
trọng số học bằng hồi quy logistic. Chỉ số: AUC và tỉ lệ kèo thành công trong 20% kèo được chấm cao nhất.
"""

import random
import sys
from datetime import datetime, timezone

import numpy as np

from app.application.service.matchmaking_model import _sigmoid, auc, features, fit, label
from app.infrastructure.demo.matchmaking_simulation import build_sessions

NOW = datetime(2026, 12, 1, 5, 0, tzinfo=timezone.utc)
TRAIN_SHARE = 0.7
TOP_SHARE = 0.2


def precision_at_top(y: np.ndarray, scores: np.ndarray, share: float = TOP_SHARE) -> float:
    count = max(1, round(len(y) * share))
    return float(y[np.argsort(-scores, kind="stable")[:count]].mean())


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # console Windows mặc định cp1252
    rows = [(s, label(s)) for s in build_sessions(NOW)]
    rows = sorted([(s, y) for s, y in rows if y is not None], key=lambda item: (item[0].play_date, item[0].matched_at))
    cut = round(len(rows) * TRAIN_SHARE)
    train, test = rows[:cut], rows[cut:]

    x_train = np.vstack([features(s.score_breakdown) for s, _ in train])
    y_train = np.array([y for _, y in train], dtype=float)
    x_test = np.vstack([features(s.score_breakdown) for s, _ in test])
    y_test = np.array([y for _, y in test], dtype=float)
    weights, bias = fit(x_train, y_train)

    rng = random.Random(7)
    methods = {
        "Ngẫu nhiên": np.array([rng.random() for _ in test]),
        "Chỉ khoảng cách": np.array([s.score_breakdown.distance_score for s, _ in test]),
        "Chỉ ELO": np.array([s.score_breakdown.elo_score for s, _ in test]),
        "7 tiêu chí (viết tay)": np.array([s.score_breakdown.total_score for s, _ in test]),
        "7 tiêu chí (hồi quy logistic)": _sigmoid(x_test @ weights + bias),
    }
    print(f"Kèo có nhãn: {len(rows)} | học: {len(train)} ({train[0][0].play_date} → {train[-1][0].play_date})"
          f" | đo: {len(test)} ({test[0][0].play_date} → {test[-1][0].play_date})")
    print(f"Tỉ lệ thành công chung của tập đo: {y_test.mean():.3f}")
    for name, scores in methods.items():
        print(f"  {name:<30} AUC {auc(y_test, scores):.3f} | thành công trong top 20%: "
              f"{precision_at_top(y_test, scores):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
