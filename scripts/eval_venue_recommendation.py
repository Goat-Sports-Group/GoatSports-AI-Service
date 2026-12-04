"""Đánh giá offline gợi ý sân: giấu lượt đặt sân cuối của mỗi người, xem sân đó có lọt top K gợi ý không.

    python -m scripts.eval_venue_recommendation

Dữ liệu mô phỏng có nhãn: mỗi người có nhà, môn chính, mức giá quen; chọn sân theo một "sự thật ngầm" (đúng môn,
càng gần càng dễ chọn, giá hợp túi tiền, đánh giá tốt, hay quay lại sân quen). Lượt đặt cuối là nhãn. So
``RecommendationService`` (có lịch sử và khi chưa có lịch sử) với ba mốc: ngẫu nhiên, gần nhất, đánh giá cao nhất.
Chỉ số: Hit@K và NDCG@K.
"""

import argparse
import math
import random
import sys
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

from app.application.dto.response.models import VenueRecommendation
from app.application.service.recommendation_service import RecommendationService, bayesian_rating
from app.domain.entity.models import UserInteraction
from app.domain.enums import InteractionType, RecommendationTargetType, SportType

NOW = datetime(2026, 12, 1, tzinfo=timezone.utc)
RADIUS_KM = 30.0
SPORTS = list(SportType)


def _km(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def synthetic(users: int = 200, venues: int = 80, seed: int = 11):
    """Thành phố 24 × 24 km; mỗi sân 1–3 môn; mỗi người 4–10 lượt đặt trong 60 ngày."""
    rng = random.Random(seed)
    venue_rows = []
    for _ in range(venues):
        reviews = rng.randint(0, 60)
        venue_rows.append({
            "id": uuid4(),
            "at": (rng.uniform(0, 24), rng.uniform(0, 24)),
            "sports": set(rng.sample(SPORTS, k=rng.randint(1, 3))),
            "price": rng.choice([80_000, 120_000, 180_000, 250_000, 350_000, 450_000]),
            "rating": round(rng.uniform(3.0, 5.0), 1) if reviews else 0.0,
            "reviews": reviews,
        })
    people = []
    for _ in range(users):
        home = (rng.uniform(0, 24), rng.uniform(0, 24))
        sport = rng.choice(SPORTS)
        budget = rng.choice([100_000, 200_000, 350_000])
        bookings: list[dict] = []
        for step in range(rng.randint(4, 10)):
            # 50% quay lại một sân đã đặt; còn lại chọn mới theo sự thật ngầm.
            same_sport = [b for b in bookings if b["sport"] == sport]
            if same_sport and rng.random() < 0.5:
                venue = rng.choice(same_sport)["venue"]
            else:
                pool = [v for v in venue_rows if sport in v["sports"] and _km(home, v["at"]) <= RADIUS_KM]
                utility = [
                    math.exp(-_km(home, v["at"]) / 4.0)
                    * math.exp(-abs(v["price"] - budget) / 150_000)
                    * (0.5 + bayesian_rating(v["rating"], v["reviews"]) / 5.0)
                    for v in pool
                ]
                venue = rng.choices(pool, weights=utility)[0]
            bookings.append({"venue": venue, "sport": sport,
                             "at": NOW - timedelta(days=60) + timedelta(days=step * 6, hours=rng.randint(0, 48))})
        people.append({"id": uuid4(), "home": home, "bookings": bookings})
    return venue_rows, people


class Repository:
    def __init__(self, interactions: list[UserInteraction]):
        self.interactions = interactions
        self.model = None

    def find_active_model(self, _):
        return self.model

    def save_model_version(self, model):
        self.model = model
        return model

    def is_personalization_enabled(self, _):
        return True

    def find_interactions(self, user_id=None, target_type=None, limit=20_000, since=None):
        return [i for i in self.interactions if (user_id is None or i.user_id == user_id)][:limit]


class VenueClient:
    def __init__(self, candidates: list[VenueRecommendation]):
        self.candidates = candidates

    def recommend(self, *_, **__):
        return [c.model_copy() for c in self.candidates], None


def _interaction(user: UUID, booking: dict) -> UserInteraction:
    venue = booking["venue"]
    return UserInteraction(
        user_id=user, target_id=venue["id"], target_type=RecommendationTargetType.VENUE,
        interaction_type=InteractionType.BOOKING, sport_type=booking["sport"],
        metadata={"price": venue["price"], "rating": venue["rating"]}, occurred_at=booking["at"],
    )


def _ndcg(ranked: list[UUID], target: UUID, k: int) -> float:
    return next((1 / math.log2(i + 2) for i, v in enumerate(ranked[:k]) if v == target), 0.0)


def evaluate(k: int) -> None:
    venue_rows, people = synthetic()
    rng = random.Random(3)
    totals = {name: [0.0, 0.0] for name in
              ("Ngẫu nhiên", "Gần nhất", "Đánh giá cao nhất", "Chưa có lịch sử (khoảng cách + đánh giá)",
               "Cá nhân hóa (cosine + khoảng cách + đánh giá + sân quen)")}
    sizes = []
    for person in people:
        *history, held_out = person["bookings"]
        sport = held_out["sport"]
        candidates = [
            VenueRecommendation(
                venue_id=v["id"], venue_name="Sân", sport_types=[s.value for s in v["sports"]], address="",
                distance_km=round(_km(person["home"], v["at"]), 2), rating=v["rating"], total_reviews=v["reviews"],
                min_price=v["price"], max_price=v["price"], score=0.0, match_reason="",
            )
            for v in venue_rows if sport in v["sports"] and _km(person["home"], v["at"]) <= RADIUS_KM
        ]
        sizes.append(len(candidates))
        target = held_out["venue"]["id"]
        client = VenueClient(candidates)
        lat, lng = person["home"]

        def service(interactions):
            ranked = RecommendationService(client, Repository(interactions), clock=lambda: NOW).get_recommendations(
                user_id=person["id"], user_lat=lat, user_lng=lng, sport_type=sport,
                max_results=len(candidates), radius_km=RADIUS_KM)
            return [c.venue_id for c in ranked]

        rankings = {
            "Ngẫu nhiên": rng.sample([c.venue_id for c in candidates], len(candidates)),
            "Gần nhất": [c.venue_id for c in sorted(candidates, key=lambda c: c.distance_km)],
            "Đánh giá cao nhất": [c.venue_id for c in sorted(
                candidates, key=lambda c: -bayesian_rating(c.rating, c.total_reviews))],
            "Chưa có lịch sử (khoảng cách + đánh giá)": service([]),
            "Cá nhân hóa (cosine + khoảng cách + đánh giá + sân quen)":
                service([_interaction(person["id"], b) for b in history]),
        }
        for name, ranked in rankings.items():
            totals[name][0] += target in ranked[:k]
            totals[name][1] += _ndcg(ranked, target, k)

    print(f"Người được đánh giá: {len(people)} | Sân: {len(venue_rows)} | Ứng viên mỗi người: "
          f"trung bình {sum(sizes) / len(sizes):.1f} sân")
    for name, (hits, ndcg) in totals.items():
        print(f"  {name:<58} Hit@{k}: {hits / len(people):.3f} | NDCG@{k}: {ndcg / len(people):.3f}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("-k", type=int, default=5)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # console Windows mặc định cp1252
    evaluate(args.k)
    return 0


if __name__ == "__main__":
    sys.exit(main())
