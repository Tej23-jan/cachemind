from app.cache import lookup, store


def test_exact_cache_hit():
    store("test-tenant", "test-model", "What is FastAPI?", "A modern Python web framework.", 40, 300)
    res = lookup("test-tenant", "test-model", "What is FastAPI?", 0.90)
    assert res is not None
    assert res["hit_type"] == "exact"
    assert res["similarity_score"] == 1.0


def test_semantic_cache_hit():
    store("test-tenant", "test-model", "How do I reset my hostel Wi-Fi password?", "Use the IT portal.", 50, 300)
    res = lookup("test-tenant", "test-model", "Where can I change my hostel wifi password?", 0.85)
    assert res is not None
    assert res["hit_type"] == "semantic"
    assert res["similarity_score"] >= 0.85


def test_no_false_positive():
    store("test-tenant", "test-model", "What is the capital of France?", "Paris.", 20, 300)
    res = lookup("test-tenant", "test-model", "How do I install Docker on Windows?", 0.85)
    assert res is None