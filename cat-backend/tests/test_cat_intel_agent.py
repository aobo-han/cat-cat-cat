import json
import os
from datetime import datetime, timedelta
from unittest.mock import Mock

os.environ.setdefault("JWT_SECRET", "test-jwt-secret-key-for-pytest")
os.environ.setdefault("ADMIN_PASSWORD", "testadmin123")
os.environ.setdefault("DATABASE_URL", "sqlite://")
os.environ.setdefault("INIT_DEMO_USER", "0")

import pytest
from fastapi.testclient import TestClient
from passlib.context import CryptContext
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app import models
from app.agents import provider, runtime, tools
from app.agents.cat_intel import answer_cat_intel
from app.agents.schemas import CatIntelContext, CatIntelRequest
from app.api.auth import create_token
from app.api.gamification import route_story
from app.api.routes import recommendations
from app.database import Base, get_db
from app.time_utils import utc_now


engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)


@pytest.fixture()
def db():
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    session = Session()
    try:
        yield session
    finally:
        session.close()


def seed(db):
    user = models.User(username="intel", password_hash=CryptContext(schemes=["bcrypt"]).hash("password123"), nickname="情报员")
    orange = models.Cat(name="橙子", aliases="小橙", location="光草")
    black = models.Cat(name="小黑", location="北区")
    db.add_all([user, orange, black])
    db.commit()
    now = datetime.now()
    sightings = [
        models.Sighting(cat_id=orange.id, user_id=user.id, status="approved", location_name="光草", latitude=31.3000, longitude=121.5000, created_at=now),
        models.Sighting(cat_id=orange.id, user_id=user.id, status="approved", location_name="光草", latitude=31.3001, longitude=121.5001, created_at=now - timedelta(days=1)),
        models.Sighting(cat_id=black.id, user_id=user.id, status="approved", location_name="北区", latitude=31.3100, longitude=121.5100, created_at=now - timedelta(days=2)),
        models.Sighting(cat_id=black.id, user_id=user.id, status="pending", location_name="光草", latitude=31.3000, longitude=121.5000, created_at=now),
    ]
    db.add_all(sightings)
    db.commit()
    return user, orange, black


def test_cat_question_uses_approved_activity(db):
    _, orange, _ = seed(db)
    result = answer_cat_intel(db, CatIntelRequest(message="橙子最近在哪里出现？"))
    assert result.intent == "cat_activity"
    assert "2 条" in result.answer
    assert "光草" in result.answer
    assert result.actions[0].params["cat_id"] == orange.id


def test_location_question_excludes_pending_sightings(db):
    seed(db)
    result = answer_cat_intel(db, CatIntelRequest(message="光草最近有哪些猫？"))
    assert result.intent == "location_activity"
    assert "橙子（2 次）" in result.answer
    assert "小黑" not in result.answer


def test_nearby_question_uses_runtime_location(db):
    seed(db)
    request = CatIntelRequest(
        message="我附近有什么猫？",
        context=CatIntelContext(latitude=31.3000, longitude=121.5000),
    )
    result = answer_cat_intel(db, request)
    assert result.intent == "nearby_activity"
    assert "橙子" in result.answer
    assert "小黑" not in result.answer


def test_route_question_returns_action(db):
    seed(db)
    result = answer_cat_intel(db, CatIntelRequest(message="帮我规划一条半小时路线"))
    assert result.intent == "route_recommendation"
    assert result.actions[0].type == "start_route"
    assert "光草" in result.answer


def test_api_requires_auth_and_returns_structured_answer(db):
    user, _, _ = seed(db)
    from app.main import app

    def override_db():
        yield db

    previous_override = app.dependency_overrides.get(get_db)
    app.dependency_overrides[get_db] = override_db
    try:
        client = TestClient(app)
        assert client.post("/api/agents/cat-intel/messages", json={"message": "哪里有猫？"}).status_code == 401
        response = client.post(
            "/api/agents/cat-intel/messages",
            json={"message": "哪里有猫？"},
            headers={"Authorization": f"Bearer {create_token(user)}"},
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["mode"] == "fallback"
        assert payload["evidence"]
        assert payload["actions"]
    finally:
        if previous_override is None:
            app.dependency_overrides.pop(get_db, None)
        else:
            app.dependency_overrides[get_db] = previous_override


def plan(*queries):
    return {"tool_calls": [
        {"id": str(index), "function": {"name": name, "arguments": json.dumps(args)}}
        for index, (name, args) in enumerate(queries)
    ]}


@pytest.fixture
def planner(monkeypatch):
    monkeypatch.setattr(provider, "is_configured", lambda: True)
    complete = Mock()
    monkeypatch.setattr(provider, "complete", complete)
    return complete


def observe(db, hour=6, status="approved"):
    cat = models.Cat(name="小橘", location="档案旧址")
    db.add(cat)
    db.flush()
    when = (utc_now() - timedelta(days=1)).replace(hour=hour, minute=0, second=0, microsecond=0)
    db.add(models.Sighting(cat_id=cat.id, status=status, location_name="光草",
                           latitude=31.30, longitude=121.50, created_at=when))
    db.commit()
    return when


@pytest.mark.parametrize("name, args", [
    ("cat_activity", {"cat_name": "小橘"}),
    ("location_activity", {"location": "光草"}),
    ("nearby_activity", {"latitude": 0, "longitude": 0}),
    ("hotspots", {}),
])
@pytest.mark.parametrize("status", ["approved", "pending"])
def test_tool_answers_only_render_approved_facts(db, planner, name, args, status):
    when = observe(db, status=status)
    planner.side_effect = [plan((name, args)), {"content": "现在一定能在虚构地点见到小橘。"}]
    req = CatIntelRequest(message="光草附近有小橘吗？",
                          context=CatIntelContext(latitude=31.30, longitude=121.50))
    result = runtime.run_cat_intel(db, req)
    assert result.mode == "agent"
    assert "虚构地点" not in result.answer and "档案旧址" not in result.answer
    if status == "approved":
        assert result.confidence == "low"
        assert [item.observed_at for item in result.evidence] == [when]
    else:
        assert result.confidence == "none"
        assert result.evidence == []


@pytest.mark.parametrize("hour, label, slot", [
    (21, "清晨", "morning"), (3, "午间", "noon"), (6, "午后", "afternoon"),
    (10, "傍晚", "evening"), (16, "凌晨", None),
])
def test_activity_and_route_use_the_same_campus_clock(db, hour, label, slot):
    observe(db, hour=hour)
    response = answer_cat_intel(db, CatIntelRequest(message="小橘几点出现？"))
    assert f"时段是{label}" in response.answer
    for candidate in ("morning", "noon", "afternoon", "evening", "anytime"):
        route = recommendations(time_slot=candidate, limit=4, days=14, db=db)
        assert bool(route["stops"]) == (candidate in (slot, "anytime"))
        story = route_story(time_slot=candidate, limit=4, days=14, db=db)
        assert bool(story["stops"]) == bool(route["stops"])


@pytest.mark.parametrize("batches", [(4,), (1, 3)])
def test_tool_budget_counts_each_dispatch_across_turns(db, planner, monkeypatch, batches):
    observe(db)
    monkeypatch.setattr(runtime.settings, "AGENT_MAX_TOOL_CALLS", 3)
    hotspots = Mock(wraps=tools.hotspots)
    monkeypatch.setattr(tools, "hotspots", hotspots)
    planner.side_effect = [plan(*([("hotspots", {})] * size)) for size in batches]
    result = runtime.run_cat_intel(db, CatIntelRequest(message="哪里有猫？"))
    assert hotspots.call_count == 3
    assert planner.call_count == len(batches)
    assert len(result.evidence) == 1
    assert result.answer.count("光草") == 1


def test_planner_failure_preserves_evidence_and_rejects_invented_location(db, planner):
    when = observe(db)
    req = CatIntelRequest(message="查询热点")
    planner.side_effect = [plan(("hotspots", {})), provider.AgentProviderError("timeout")]
    result = runtime.run_cat_intel(db, req)
    assert result.mode == "agent" and result.evidence[0].observed_at == when
    planner.side_effect = [plan(("location_activity", {"location": "虚构地点"}))]
    fallback = runtime.run_cat_intel(db, req)
    assert fallback.mode == "fallback" and "虚构地点" not in fallback.answer
