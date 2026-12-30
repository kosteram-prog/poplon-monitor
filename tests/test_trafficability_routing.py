"""Drogi OSM i trasy (trafficability/roads.py, routing.py) — bez sieci."""
import numpy as np
import pytest

from trafficability import roads, routing


def test_road_class_and_maxweight():
    assert roads.road_class({"highway": "secondary"}) == 1
    assert roads.road_class({"highway": "track"}) == 2
    assert roads.road_class({"highway": "track", "tracktype": "grade1"}) == 1
    assert roads.road_class({"highway": "unclassified", "surface": "gravel"}) == 3
    assert roads.road_class({"highway": "track", "tracktype": "grade2"}) == 3
    assert roads.road_class({"highway": "track", "surface": "dirt"}) == 2
    assert roads.road_class({"highway": "service", "surface": "asphalt"}) == 1
    assert roads.road_class({"highway": "footway"}) == 0 and roads.road_class({"waterway": "river"}) == 0
    assert roads.maxweight_t({"maxweight": "15 t"}) == 15 and roads.maxweight_t({"maxweight": "3,5"}) == 3.5
    assert roads.maxweight_t({"maxweight": "none"}) == 0 and roads.maxweight_t({}) == 0


def test_rasterize_paved_over_unpaved_and_water():
    from pyproj import Transformer
    t = Transformer.from_crs(32634, 4326, always_xy=True)
    bbox = (500000, 5800000, 502000, 5802000)
    def ll(x, y):
        return t.transform(x, y)
    ways = [([ll(500010, 5801000), ll(501990, 5801000)], {"highway": "track"}),
            ([ll(501000, 5800010), ll(501000, 5801990)], {"highway": "tertiary", "bridge": "yes", "maxweight": "10"}),
            ([ll(500500, 5800010), ll(500500, 5801990)], {"waterway": "river"})]
    lay = roads.rasterize(ways, bbox, 32634, (100, 100))
    assert lay["road"][50, 10] == 2 and lay["road"][10, 50] == 1 and lay["road"][50, 50] == 1
    assert lay["bridge"][10, 50] and lay["maxweight"][10, 50] == 10
    assert lay["water"][10, 25] == 3 and lay["water"][50, 25] == 3      # rzeka pod drogą gruntową (przepust)


def _world(n=60):
    road = {k: np.zeros((n, n), np.uint8) for k in ("road", "water")}
    road["maxweight"] = np.zeros((n, n), np.float32)
    road["bridge"] = np.zeros((n, n), bool)
    road["road"][5, :] = 1                      # asfalt na północy
    road["road"][5:, 5] = 1
    road["road"][5:, 55] = 1
    road["water"][:, 30] = 3                    # rzeka z mostem tylko na asfalcie (wiersz 5)
    forest = np.zeros((n, n), bool)
    st = np.zeros((n, n), int)
    return road, forest, st


def test_route_prefers_offroad_when_go_and_bridge_when_river():
    road, forest, st = _world()
    cost = routing.cost_grid("terenowy", road, st, st, forest)
    path, secs, s, e = routing.route(cost, (50, 5), (50, 55))
    assert path is not None and any(r == 5 for r, c in path if c == 30)    # przez most
    # bez rzeki teren otwarty GO jest krótszy niż objazd asfaltem
    c_river = routing.cost_grid("gasienicowy_ciezki", road, st, st, forest)
    _, secs_river, _, _ = routing.route(c_river, (50, 5), (50, 55))
    road["water"][:] = 0                        # bez rzeki: wolny gąsienicowy jedzie wprost przez teren GO
    cost = routing.cost_grid("gasienicowy_ciezki", road, st, st, forest)
    path2, secs2, _, _ = routing.route(cost, (50, 5), (50, 55))
    assert min(r for r, c in path2) > 40 and secs2 < secs_river


def test_nogo_and_forest_block_offroad_paved_only_and_maxweight():
    road, forest, st = _world()
    st[:] = 2
    cost = routing.cost_grid("osobowy", road, st, st, forest)
    path, *_ = routing.route(cost, (50, 5), (50, 55))
    assert path is not None and all(road["road"][r, c] == 1 for r, c in path)
    road["maxweight"][5, 28:33] = 10.0
    cost = routing.cost_grid("gasienicowy_ciezki", road, st, st, forest)
    assert routing.route(cost, (50, 5), (50, 55))[0] is None
    assert routing.route(routing.cost_grid("osobowy", road, st, st, forest), (50, 5), (50, 55))[0] is not None
    st[:] = 0
    forest[:] = True
    pav = routing.cost_grid("terenowy", road, st, st, forest, paved_only=True)
    assert (pav[road["road"] == 0] < 0).all()


def test_streams_block_road_vehicles_only_and_snap():
    road, forest, st = _world()
    road["water"][:, 30] = 2
    c_car = routing.cost_grid("osobowy", road, st, st, forest)
    c_4x4 = routing.cost_grid("terenowy", road, st, st, forest)
    assert c_car[50, 30] < 0 and c_4x4[50, 30] > c_4x4[50, 29]
    c_car[40, 20] = -1
    assert routing._snap(c_car, (40, 20)) != (40, 20)
    road["road"][5, :] = 0                      # bez mostu: jedyna droga to bród
    road["road"][5, 5] = road["road"][5, 55] = 1
    c_4x4 = routing.cost_grid("terenowy", road, st, st, forest)
    segs = routing.describe(routing.route(c_4x4, (50, 6), (50, 54))[0], road, st, st)
    assert any(k[2] == "brod" for k, _ in segs)


def test_gravel_survives_when_dirt_fails_and_paved_only_snaps_far():
    road, forest, st = _world()
    road["water"][:] = 0
    road["road"][5, :] = 0
    road["road"][50, 5:56] = 3                      # szuter łączy dwie drogi utwardzone
    st_bad = np.full(st.shape, 2)
    st_ok = np.zeros_like(st)
    c = routing.cost_grid("osobowy", road, st_bad, st_bad, forest, status_gravel=st_ok)
    path, *_ = routing.route(c, (55, 5), (55, 55))
    assert path is not None and any(road["road"][r, k] == 3 for r, k in path)
    assert routing.route(routing.cost_grid("osobowy", road, st_bad, st_bad, forest), (55, 5), (55, 55))[0] is None
    road["road"][50, 5:56] = 1
    pav = routing.cost_grid("osobowy", road, st, st, forest, paved_only=True)
    assert routing.route(pav, (30, 30), (55, 30))[0] is None                       # za daleko dla zwykłego przyciągania
    assert routing.route(pav, (30, 30), (55, 30), snap_px=60)[0] is not None


def test_crossing_points_split_bridge_and_culvert():
    n = 20
    lay = {"road": np.zeros((n, n), np.uint8), "water": np.zeros((n, n), np.uint8),
           "bridge": np.zeros((n, n), bool), "maxweight": np.zeros((n, n), np.float32)}
    lay["road"][10, :] = 1
    lay["water"][8:13, 8] = 3
    lay["bridge"][10, 7:11] = True
    lay["maxweight"][10, 8] = 12
    lay["road"][4, :] = 2
    lay["water"][2:7, 15] = 2
    pts = roads.crossing_points(lay)
    assert len(pts) == 2
    most = next(p for p in pts if p["rodzaj"] == "most")
    assert most["ciek"] == "rzeka" and most["maxweight_t"] == 12.0 and most["nawierzchnia"] == "utwardzona"
    culvert = next(p for p in pts if p["rodzaj"] == "przepust")
    assert culvert["ciek"] == "strumień" and culvert["nawierzchnia"] == "gruntowa"
    assert roads.crossing_kind(0, 3, False) is None and roads.crossing_kind(0, 2, False) == "brod"


def test_describe_names_bridge_crossing():
    road, forest, st = _world()
    road["bridge"][5, 28:33] = True
    path, *_ = routing.route(routing.cost_grid("osobowy", road, st, st, forest), (50, 5), (50, 55))
    segs = routing.describe(path, road, st, st)
    assert any(k[2] == "most" and k[3] == 3 for k, _ in segs)


def test_isolated_pocket_near_start_does_not_trap_route():
    road, forest, st = _world()
    road["water"][:] = 0
    st[:] = 2                                   # teren NO-GO
    st[48, 9] = 0                               # odcięta "wysepka" tuż przy starcie
    c = routing.cost_grid("osobowy", road, st, st, forest)
    path, secs, s, e = routing.route(c, (48, 10), (50, 55))
    assert path is not None and s != (48, 9) and road["road"][s] == 1
