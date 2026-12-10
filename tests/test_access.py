"""Per-operator access (utm/access.py) through the live server's own request handler: login and logout, 401 / 403, each
operator's view of /api/state, /api/flightlog, /api/track and the bookings, the admin's view, the dashboard's data/ folder
and --no-auth. The simulation is not run: a small stand-in for LiveUTM, a real flight log database."""

import http.client
import json
import os
import sys
import threading
from http.server import ThreadingHTTPServer

import pytest

from utm import access as acc
from utm import flight_db

ROOT = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

SC = {'name': 'live-test', 'seed': 7, 'map': {'map': 'osm-crop'}}
SPEEDS = {'v_cruise': 1.5, 'v_climb': 0.5, 'v_descent': 0.5, 'v_descent_high': 1.0, 'slow_band_m': 3.0, 'start_z': 1.0}
CODES = {'admin': 'a-pass', 'op0': 'zero-pass', 'op1': 'one-pass', 'Hospital': 'h-pass'}


def flight(i, operator):
    return {'id': f'f{i}', 'kind': 'flight', 'operator': operator, 'from': 'Depot', 'to': 'Shop', 'status': 'waiting', 't_dep': 10.0,
            'arrival': 40.0, 'layer_z': 4.0, 'slot': i, 'replans': 0, 'pos': [-10.0, -13.0, 1.0],
            'route': [[-10.0, -13.0, 1.0], [-10.0, -13.0, 4.0], [8.0, -13.0, 4.0], [8.0, -13.0, 1.0]]}


class FakeLive:
    """What the handler uses of LiveUTM."""

    def __init__(self, db_path, providers=False):
        self.rec = flight_db.LiveRecorder(db_path, SC, speed=1.0, speeds=SPEEDS)
        self.providers = providers
        self.db_path, self.hubs, self.snap = db_path, {'op0': 'Depot', 'op1': 'Depot 2'}, {'t': 5.0}
        self.flights = [flight(0, 'op0'), flight(1, 'op1'), flight(2, 'op0')]
        self.events, self.booked = [], []
        for f in self.flights if providers else ():
            f['provider'] = 'P0' if f['operator'] == 'op0' else 'P1'
        for f in self.flights:
            self.rec.booked(f, 1.0, layer=1)
            self.events.append({'t': 1.0, 'type': 'booked', 'text': f"{f['operator']}: {f['id']} approved", 'flight': f['id'],
                                'node': f['operator']})
            self.rec.event(self.events[-1])
        self.events.append({'t': 2.0, 'type': 'log', 'text': 'f1: something', 'flight': 'f1'})   # no node: found by its flight
        if providers:                             # the authority's zone, and a P1 note about none of P0's flights
            self.events += [{'t': 3.0, 'type': 'zone_on', 'text': 'No-fly zone closed', 'source': 'authority',
                             'detail': {'flights': ['f0', 'f1'], 'by_provider': {'P0': ['f0'], 'P1': ['f1']}}},
                            {'t': 3.0, 'type': 'note', 'text': 'P1 only', 'provider': 'P1'}]

    def scene(self):
        return {'name': 'live-test', 'operators': ['op0', 'op1', 'Hospital'], 'places': []}

    def state(self, since=0):
        out = {'t': 5.0, 'free': 3, 'flights': [dict(f) for f in self.flights], 'events': self.events[since:], 'n_events': len(self.events)}
        if self.providers:
            out['fleet'] = {'op0': 4, 'op1': 4, 'Hospital': 2}
            out['providers'] = {'map': 'op0=P0,*=P1', 'bookings': 3, 'lookups': 10, 'providers': [
                {'name': 'P0', 'operators': ['op0'], 'others': False, 'approved': 2, 'rejected': 0},
                {'name': 'P1', 'operators': ['op1'], 'others': True, 'approved': 1, 'rejected': 0}],
                'pairs': [{'from': 'P0', 'to': 'P1', 'requests': 4, 'rows': 9}, {'from': 'P1', 'to': 'P0', 'requests': 2, 'rows': 3},
                          {'from': 'P1', 'to': 'P2', 'requests': 1, 'rows': 1}]}
        return out

    def request(self, operator, to, frm=None, pad=None):
        self.booked.append(('request', operator, to))
        return {'flight': 'f9', 'status': 'approved', 'from': 'Depot', 'to': to}

    def emergency(self, operator, frm, to, layer=None):
        self.booked.append(('emergency', operator, to))
        return {'flight': 'emergency_0', 'status': 'approved', 'from': frm, 'to': to}


@pytest.fixture
def srv(tmp_path):
    import utm_server
    root = tmp_path / 'dash'
    (root / 'data').mkdir(parents=True)
    (root / 'index.html').write_text('<html>page</html>')
    (root / 'data' / 'flight_log.json').write_text('{"flights": ["every operator"]}')
    (root / 'data' / 'ecity_demo.json').write_text('{}')
    live = FakeLive(str(tmp_path / 'live.db'))
    access = acc.Access({r: acc.hash_passcode(p, iterations=1000) for r, p in CODES.items()})
    httpd = ThreadingHTTPServer(('127.0.0.1', 0), utm_server.handler(live, str(root), access))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    live.port, live.access, live.httpd = httpd.server_address[1], access, httpd
    yield live
    httpd.shutdown()
    httpd.server_close()
    live.rec.close()


class Client:
    def __init__(self, live):
        self.port, self.cookie = live.port, None

    def call(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=10)
        h = dict(headers or {})
        if self.cookie:
            h['Cookie'] = self.cookie
        c.request(method, path, json.dumps(body) if body is not None else None, h)
        r = c.getresponse()
        raw = r.read()
        sc = r.getheader('Set-Cookie')
        if sc:
            self.cookie = sc.split(';')[0] if not sc.split(';')[0].endswith('=') else None
        try:
            return r.status, json.loads(raw)
        except ValueError:
            return r.status, raw.decode(errors='replace')

    def get(self, path):
        return self.call('GET', path)

    def post(self, path, body):
        return self.call('POST', path, body)

    def login(self, role):
        st, _ = self.post('/api/login', {'role': role, 'passcode': CODES[role]})
        assert st == 200
        return self


def as_(live, role):
    return Client(live).login(role)


# ------------------------------------------------------------------ login and logout
def test_login_sets_an_httponly_session_and_logout_ends_it(srv):
    c = http.client.HTTPConnection('127.0.0.1', srv.port)
    c.request('POST', '/api/login', json.dumps({'role': 'op0', 'passcode': 'zero-pass'}))
    r = c.getresponse()
    assert r.status == 200 and json.loads(r.read()) == {'role': 'op0', 'admin': False, 'no_auth': False, 'kind': 'operator',
                                                         'operators': ['op0']}
    cookie = r.getheader('Set-Cookie')
    assert 'HttpOnly' in cookie and 'SameSite=Strict' in cookie and cookie.startswith('utm_session=')
    me = Client(srv)
    me.cookie = cookie.split(';')[0]
    assert me.get('/api/me')[1]['role'] == 'op0'
    assert me.post('/api/logout', {})[0] == 200
    me.cookie = cookie.split(';')[0]                           # the old token is dead
    assert me.get('/api/me')[0] == 401 and me.get('/api/state')[0] == 401


@pytest.mark.parametrize('role,code', [('op0', 'wrong'), ('op0', ''), ('op0', 'one-pass'), ('nobody', 'zero-pass'), ('', '')])
def test_a_wrong_passcode_or_role_is_refused(srv, role, code):
    c = Client(srv)
    st, body = c.post('/api/login', {'role': role, 'passcode': code})
    assert st == 401 and c.cookie is None and c.get('/api/state')[0] == 401


def test_sessions_expire(srv):
    t = [1000.0]
    srv.access.clock = lambda: t[0]
    c = as_(srv, 'op0')
    assert c.get('/api/state')[0] == 200
    t[0] += acc.SESSION_S + 1
    assert c.get('/api/state')[0] == 401


def test_the_scene_is_public_and_lists_the_roles(srv):
    st, scene = Client(srv).get('/api/scene')
    assert st == 200 and scene['roles'] == ['admin', 'Hospital', 'op0', 'op1']


# ------------------------------------------------------------------ 401 without a session
@pytest.mark.parametrize('method,path', [('GET', '/api/state'), ('GET', '/api/flightlog'), ('GET', '/api/track?flight=f0'),
                                         ('POST', '/api/request'), ('POST', '/api/emergency'), ('GET', '/data/flight_log.json')])
def test_no_session_is_401(srv, method, path):
    assert Client(srv).call(method, path, {} if method == 'POST' else None)[0] == 401
    assert srv.booked == []


def test_the_pages_are_served_without_a_session(srv):
    assert Client(srv).get('/index.html')[0] == 200


# ------------------------------------------------------------------ an operator sees only its own
def test_state_is_filtered_per_operator(srv):
    st, s = as_(srv, 'op0').get('/api/state')
    assert st == 200 and [f['id'] for f in s['flights']] == ['f0', 'f2']
    assert all(e.get('node') == 'op0' or e.get('flight') in ('f0', 'f2') for e in s['events']) and len(s['events']) == 2
    s1 = as_(srv, 'op1').get('/api/state')[1]
    assert [f['id'] for f in s1['flights']] == ['f1'] and len(s1['events']) == 2     # its booking, and the log line of its flight
    assert s1['n_events'] == s['n_events'] == 4                                      # the cursor is the server's


def test_the_flight_log_is_filtered_per_operator(srv):
    st, log = as_(srv, 'op0').get('/api/flightlog')
    assert st == 200 and {f['flight_id'] for f in log['flights']} == {'f0', 'f2'} and {f['operator'] for f in log['flights']} == {'op0'}
    assert all(f['events'] and all('f1' not in e['text'] for e in f['events']) for f in log['flights'])
    log1 = as_(srv, 'op1').get('/api/flightlog')[1]
    assert {f['flight_id'] for f in log1['flights']} == {'f1'}
    assert 'op0' not in json.dumps(log1['flights'])


def test_only_the_admin_closes_a_zone(srv):
    srv.zone = lambda polygon, for_s=None: {'status': 'approved', 'zone': 'zone_0'}
    path, body = '/api/zone', {'polygon': [[0, 0], [1, 0], [1, 1]]}
    assert Client(srv).post(path, body)[0] == 401
    assert as_(srv, 'op0').post(path, body)[0] == 403
    assert as_(srv, 'admin').post(path, body)[0] == 200


def test_an_operator_is_told_only_its_own_flights_at_risk():
    state = {'flights': [flight(0, 'op0'), flight(1, 'op1')], 'events': [], 'high': ['f0', 'f1']}
    assert acc.filter_state(state, 'op0')['high'] == ['f0']
    assert acc.filter_state(state, 'admin', True)['high'] == ['f0', 'f1']


def test_only_the_admin_switches_the_pad_queue(srv):
    srv.pad_queue = lambda on: {'status': 'ok', 'pad_queue': on}
    path, body = '/api/padqueue', {'on': True}
    assert Client(srv).post(path, body)[0] == 401
    assert as_(srv, 'op0').post(path, body)[0] == 403
    assert as_(srv, 'admin').post(path, body)[0] == 200


def test_only_the_admin_sets_a_fleet_and_an_operator_sees_its_own(srv):
    srv.set_fleet = lambda operator, size, by='admin': {'status': 'ok', 'operator': operator, 'size': size}
    path, body = '/api/fleet', {'operator': 'op0', 'size': 3}
    assert Client(srv).post(path, body)[0] == 401
    assert as_(srv, 'op0').post(path, body)[0] == 403
    assert as_(srv, 'admin').post(path, body)[0] == 200
    state = {'flights': [], 'events': [], 'fleet': {'op0': 3, 'op1': 4}}
    assert acc.filter_state(state, 'op0')['fleet'] == {'op0': 3}


def test_an_operator_cannot_open_anothers_track(srv):
    a, b = as_(srv, 'op0'), as_(srv, 'op1')
    assert a.get('/api/track?flight=f0')[0] == 200
    st, body = b.get('/api/track?flight=f0')
    assert st == 403 and 'track' not in body
    run = srv.rec.run_id
    assert b.get(f'/api/track?run={run}&flight=f0')[0] == 403 and b.get(f'/api/track?run={run}&flight=f2')[0] == 403
    assert b.get('/api/track?flight=nope')[0] == 403                   # unknown looks the same: no probing
    assert b.get('/api/track?flight=f1')[0] == 200


def test_an_operator_books_only_as_itself(srv):
    a = as_(srv, 'op0')
    assert a.post('/api/request', {'operator': 'op1', 'to': 'Shop'})[0] == 403 and srv.booked == []
    assert a.post('/api/request', {'operator': 'op0', 'to': 'Shop'})[0] == 200
    assert a.post('/api/request', {'to': 'Shop'})[0] == 200
    assert srv.booked == [('request', 'op0', 'Shop')] * 2
    assert a.post('/api/emergency', {'from': 'Clinic', 'to': 'Shop'})[0] == 403          # a delivery operator files no emergency
    h = as_(srv, 'Hospital')
    assert h.post('/api/emergency', {'operator': 'op0', 'from': 'Clinic', 'to': 'Shop'})[0] == 403
    assert h.post('/api/emergency', {'from': 'Clinic', 'to': 'Shop'})[0] == 200 and srv.booked[-1] == ('emergency', 'Hospital', 'Shop')


# ------------------------------------------------------------------ the admin sees everything
def test_admin_sees_everything_and_books_for_any_operator(srv):
    c = as_(srv, 'admin')
    assert c.get('/api/me')[1] == {'role': 'admin', 'admin': True, 'no_auth': False, 'kind': 'authority', 'operators': None}
    assert [f['id'] for f in c.get('/api/state')[1]['flights']] == ['f0', 'f1', 'f2']
    assert len(c.get('/api/state')[1]['events']) == 4
    assert {f['operator'] for f in c.get('/api/flightlog')[1]['flights']} == {'op0', 'op1'}
    assert all(c.get(f'/api/track?flight=f{i}')[0] == 200 for i in range(3))
    assert c.post('/api/request', {'operator': 'op1', 'to': 'Shop'})[0] == 200 and srv.booked == [('request', 'op1', 'Shop')]
    assert c.get('/api/track?flight=nope')[0] == 404


# ------------------------------------------------------------------ the data/ folder
@pytest.mark.parametrize('path', ['/data/flight_log.json', '/data/ecity_demo.json', '/DATA/flight_log.json', '/data%2Fflight_log.json',
                                  '/data%5Cflight_log.json', '//data/flight_log.json', '/./data/flight_log.json', '/x/../data/flight_log.json',
                                  '/data/', '/data./flight_log.json', '/data/flight_log.json::$DATA', '/%2e%2e/dash/data/flight_log.json'])
def test_an_operator_cannot_read_the_data_folder(srv, path):
    st, body = as_(srv, 'op0').get(path)
    assert st in (403, 404) and 'every operator' not in str(body)
    assert Client(srv).get(path)[0] in (401, 404)


def test_op0_cannot_fetch_flight_log_json(srv):
    st, body = as_(srv, 'op0').get('/data/flight_log.json')
    assert st == 403 and 'every operator' not in str(body)
    assert Client(srv).get('/data/flight_log.json')[0] == 401
    st, body = as_(srv, 'admin').get('/data/flight_log.json')
    assert st == 200 and body == {'flights': ['every operator']}


# ------------------------------------------------------------------ cross-site and --no-auth
def test_a_post_from_another_origin_is_refused(srv):
    c = as_(srv, 'op0')
    st, _ = c.call('POST', '/api/request', {'to': 'Shop'}, {'Origin': 'http://evil.example'})
    assert st == 403 and srv.booked == []
    assert c.call('POST', '/api/request', {'to': 'Shop'}, {'Origin': f'http://127.0.0.1:{srv.port}', 'Host': f'127.0.0.1:{srv.port}'})[0] == 200


def test_no_auth_makes_everyone_the_admin(tmp_path):
    import utm_server
    live = FakeLive(str(tmp_path / 'n.db'))
    httpd = ThreadingHTTPServer(('127.0.0.1', 0), utm_server.handler(live, str(tmp_path), acc.Access(no_auth=True)))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        live.port = httpd.server_address[1]
        c = Client(live)
        assert c.get('/api/me')[1] == {'role': 'admin', 'admin': True, 'no_auth': True, 'kind': 'authority', 'operators': None}
        assert len(c.get('/api/state')[1]['flights']) == 3 and c.get('/api/scene')[1]['no_auth'] is True
    finally:
        httpd.shutdown()
        httpd.server_close()
        live.rec.close()


# ------------------------------------------------------------------ providers (--providers)
PCODES = {**CODES, 'P0': 'p0-pass', 'P1': 'p1-pass'}
OF = {'op0': 'P0', 'op1': 'P1', 'Hospital': 'P1'}


@pytest.fixture
def psrv(tmp_path):
    """The server with two providers: P0 serves op0, P1 serves op1 and the hospital."""
    import utm_server
    live = FakeLive(str(tmp_path / 'p.db'), providers=True)
    access = acc.Access({r: acc.hash_passcode(p, iterations=1000) for r, p in PCODES.items()}).set_providers(OF)
    httpd = ThreadingHTTPServer(('127.0.0.1', 0), utm_server.handler(live, str(tmp_path), access))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    live.port, live.access = httpd.server_address[1], access
    yield live
    httpd.shutdown()
    httpd.server_close()
    live.rec.close()


def pas(live, role):
    c = Client(live)
    assert c.post('/api/login', {'role': role, 'passcode': PCODES[role]})[0] == 200
    return c


def test_a_provider_logs_in_as_itself_and_sees_only_what_it_handles(psrv):
    assert psrv.access.role_names(['op0', 'op1', 'Hospital']) == ['admin', 'P0', 'P1', 'Hospital', 'op0', 'op1']
    p0 = pas(psrv, 'P0')
    assert p0.get('/api/me')[1] == {'role': 'P0', 'admin': False, 'no_auth': False, 'kind': 'provider', 'operators': ['op0']}
    st = p0.get('/api/state')[1]
    assert [f['id'] for f in st['flights']] == ['f0', 'f2']
    assert {e.get('flight') for e in st['events']} == {'f0', 'f2', None} and any(e['type'] == 'zone_on' for e in st['events'])
    assert not any(e['text'] == 'P1 only' for e in st['events'])                  # another provider's own note
    pv = st['providers']
    assert [q['name'] for q in pv['providers']] == ['P0'] and pv['peers'] == ['P1'] and pv['bookings'] == 3
    assert all('P0' in (x['from'], x['to']) for x in pv['pairs']) and len(pv['pairs']) == 2
    assert st['fleet'] == {'op0': 4}
    assert {f['flight_id'] for f in p0.get('/api/flightlog')[1]['flights']} == {'f0', 'f2'}
    assert p0.get('/api/track?flight=f0')[0] == 200 and p0.get('/api/track?flight=f1')[0] == 403


def test_an_operator_is_told_of_the_authoritys_zone_but_not_of_its_provider_numbers(psrv):
    st = pas(psrv, 'op0').get('/api/state')[1]
    assert [f['id'] for f in st['flights']] == ['f0', 'f2'] and any(e['type'] == 'zone_on' for e in st['events'])
    assert st['providers'] == {'providers': [{'name': 'P0', 'operators': ['op0'], 'others': False}]}


def test_the_zone_notice_names_only_the_viewers_own_held_flights(psrv):
    zone = lambda c: next(e for e in c.get('/api/state')[1]['events'] if e['type'] == 'zone_on')   # noqa: E731
    assert zone(pas(psrv, 'op0'))['detail'] == {'flights': ['f0'], 'by_provider': {}}
    assert zone(pas(psrv, 'op1'))['detail'] == {'flights': ['f1'], 'by_provider': {}}
    assert zone(pas(psrv, 'P1'))['detail'] == {'flights': ['f1'], 'by_provider': {'P1': ['f1']}}
    assert zone(pas(psrv, 'admin'))['detail'] == {'flights': ['f0', 'f1'], 'by_provider': {'P0': ['f0'], 'P1': ['f1']}}
    assert psrv.events[-2]['detail']['flights'] == ['f0', 'f1']                   # the server's own copy is untouched


def test_a_provider_books_and_sets_fleets_for_its_own_operators_only(psrv):
    psrv.set_fleet = lambda operator, size, by='admin': {'status': 'ok', 'operator': operator, 'size': size, 'by': by}
    p0, p1 = pas(psrv, 'P0'), pas(psrv, 'P1')
    assert p0.post('/api/request', {'operator': 'op0', 'to': 'Shop'})[0] == 200 and psrv.booked[-1] == ('request', 'op0', 'Shop')
    assert p0.post('/api/request', {'operator': 'op1', 'to': 'Shop'})[0] == 403
    assert p0.post('/api/request', {'to': 'Shop'})[0] == 403                         # it must say for whom
    assert p0.post('/api/emergency', {'operator': 'op0', 'from': 'Clinic', 'to': 'Shop'})[0] == 403   # a delivery operator
    assert p1.post('/api/emergency', {'operator': 'Hospital', 'from': 'Clinic', 'to': 'Shop'})[0] == 200
    st, r = p0.post('/api/fleet', {'operator': 'op0', 'size': 2})
    assert st == 200 and r['by'] == 'P0'
    assert p0.post('/api/fleet', {'operator': 'op1', 'size': 2})[0] == 403
    assert pas(psrv, 'op0').post('/api/fleet', {'operator': 'op0', 'size': 2})[0] == 403
    for path in ('/api/zone', '/api/bird', '/api/padqueue'):                          # the authority's alone
        assert p0.post(path, {'polygon': [[0, 0], [1, 0], [1, 1]], 'on': True, 'place': 'Shop'})[0] == 403


def test_the_admin_opens_any_console_and_nobody_else_can(psrv):
    a = pas(psrv, 'admin')
    assert [f['id'] for f in a.get('/api/state?as=P1')[1]['flights']] == ['f1']
    assert [f['id'] for f in a.get('/api/state?as=op0')[1]['flights']] == ['f0', 'f2']
    assert {f['flight_id'] for f in a.get('/api/flightlog?as=P0')[1]['flights']} == {'f0', 'f2'}
    assert len(a.get('/api/state')[1]['flights']) == 3
    assert [f['id'] for f in pas(psrv, 'op1').get('/api/state?as=admin')[1]['flights']] == ['f1']
    assert [f['id'] for f in pas(psrv, 'P1').get('/api/state?as=P0')[1]['flights']] == ['f1']


def test_the_flight_log_keeps_who_logged_each_event(tmp_path):
    rec = flight_db.LiveRecorder(str(tmp_path / 'e.db'), SC, speeds=SPEEDS, providers={'map': 'op0=P0,*=P1', 'of': OF})
    f = {**flight(0, 'op0'), 'provider': 'P0'}
    rec.booked(f, 1.0, layer=1)
    rec.event({'t': 1.0, 'type': 'booked', 'text': 'f0 approved', 'flight': 'f0', 'node': 'op0', 'provider': 'P0',
               'source': 'planner', 'detail': {'decide_ms': 3.2, 'peers': {'P1': {'requests': 2, 'rows': 5}}}})
    rec.event({'t': 2.0, 'type': 'rejected', 'text': 'x', 'node': 'op1', 'frm': 'Depot', 'to': 'Shop', 'reason': 'full',
               'provider': 'P1', 'source': 'planner', 'detail': {'decide_ms': 1.0}})
    db = flight_db.connect(rec.path)
    log = flight_db.flightlog_dict(db)
    rows = {r['flight_id']: r for r in log['flights']}
    assert rows['f0']['provider'] == 'P0' and rows['r1']['provider'] == 'P1'
    e = rows['f0']['events'][0]
    assert (e['provider'], e['source'], e['node'], e['detail']['peers']['P1']['rows']) == ('P0', 'planner', 'op0', 5)
    assert rows['r1']['events'][0]['detail'] == {'decide_ms': 1.0}
    assert log['runs'][0]['summary']['providers']['of'] == OF
    db.close()
    rec.close()


def test_an_old_flight_log_gains_the_new_columns(tmp_path):
    import sqlite3
    path = str(tmp_path / 'old.db')
    old = sqlite3.connect(path)
    old.executescript('CREATE TABLE events (run_id TEXT NOT NULL, seq INTEGER, t REAL, flight_id TEXT, type TEXT, text TEXT, '
                      'PRIMARY KEY (run_id, seq)); INSERT INTO events VALUES ("r", 0, 1.0, "f0", "booked", "old");')
    old.close()
    db = flight_db.connect(path)
    cols = {r['name'] for r in db.execute('PRAGMA table_info(events)')}
    assert {'provider', 'source', 'node', 'detail'} <= cols
    assert flight_db.event_dict(db.execute('SELECT * FROM events').fetchone()) == {'t': 1.0, 'type': 'booked', 'text': 'old'}
    db.close()


# ------------------------------------------------------------------ the module
def test_hashes_are_salted_and_checked():
    h1, h2 = acc.hash_passcode('x'), acc.hash_passcode('x')
    assert h1 != h2 and acc.check_passcode('x', h1) and not acc.check_passcode('y', h1) and not acc.check_passcode('x', 'junk')


def test_the_shipped_demo_file_loads_with_its_documented_passcodes():
    a = acc.Access.load(acc.DEFAULT_FILE)
    for role, code in {'admin': 'admin-demo', 'op0': 'op0-demo', 'op1': 'op1-demo', 'Hospital': 'hospital-demo'}.items():
        assert a.login(role, code) and not a.login(role, 'nope')


def test_an_unknown_role_costs_one_hash_like_a_wrong_passcode(monkeypatch):
    a, real, calls = acc.Access.load(acc.DEFAULT_FILE), acc.hashlib.pbkdf2_hmac, []

    def counted(*args, **kw):
        calls.append(args[3])                                # the iterations
        return real(*args, **kw)
    monkeypatch.setattr(acc.hashlib, 'pbkdf2_hmac', counted)
    assert a.login('op0', 'nope') is None
    known, calls[:] = list(calls), []
    assert a.login('nobody', 'nope') is None
    assert calls == known == [acc.ITERATIONS]


def test_public_static_is_strict():
    ok = ['/', '/index.html', '/operator.html', '/track_logic.js', '/auth.js', '/vendor/three/three.module.js', '/osm_roads.json']
    bad = ['/data/flight_log.json', '/data', '/a/b.html', '/..%2fx.html', '/x.json', '/.hidden.html', '/x.html::$DATA', '/\\data\\x.js',
           '/vendor/three/LICENSE', '/vendor/../data/x.json', '/vendor/three/three.module.js/x', '/osm_roads.json.bak']
    assert all(acc.public_static(p) for p in ok) and not any(acc.public_static(p) for p in bad)


def test_set_passcode_rewrites_the_file_and_keeps_the_header(tmp_path):
    p = tmp_path / 'access.yaml'
    p.write_text('# DEMO\nadmin: admin\nroles:\n  admin: x\n')
    acc.set_passcode(str(p), 'op7', 'seven')
    a = acc.Access.load(str(p))
    assert p.read_text().startswith('# DEMO') and a.login('op7', 'seven') and 'op7' in a.role_names(['op7'])
