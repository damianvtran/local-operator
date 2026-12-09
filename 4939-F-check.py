"""Exercise three disposable stored sessions using the installed CLI and mock hosting."""
from pathlib import Path
import json
import os
import re
import shlex
import signal
import subprocess
import time

from local_operator import __file__ as installed_file
from local_operator.agents import AgentEditFields, AgentRegistry
from local_operator.fork import FORK_BOUNDARY_NAME, fork_session
from local_operator.network.move_team import LOCAL_BINDING_NAME
from local_operator.paths import config_dir, agent_home_dir
from local_operator.teams import TeamEditFields, TeamMember, TeamRegistry

R = Path(os.environ['FROOT'])
BUILD = Path(os.environ['FBUILD'])
LOP = BUILD / 'bin/lop'
C = config_dir()
assert C == R / 'config' and agent_home_dir() == R / 'agent-home'
assert Path(installed_file).is_relative_to(BUILD), installed_file
SESSION_DIRS = C / 'sessions'
NAME = 'release-proof'
MARKER = 'F4939-SYNTHETIC-TEAM-BRIEF-ONLY'
MOCK_REPLY = 'Hello from the mock provider!'
MASK = '<attachment-notice>'


def cli(*args, timeout=40):
    argv = [str(LOP), *args]
    print('+', shlex.join(argv), flush=True)
    p = subprocess.run(argv, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       stdin=subprocess.DEVNULL, timeout=timeout, check=False)
    print(f'rc={p.returncode}\n{p.stdout}{p.stderr}', flush=True)
    p.check_returncode()
    return p.stdout, p.stderr


def sessions():
    if not SESSION_DIRS.is_dir():
        return set()
    return {p for p in SESSION_DIRS.iterdir() if (p / 'transcript.jsonl').is_file()}


def rows(d):
    out = []
    for line in (d / 'transcript.jsonl').read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # Only the uncommitted trailing line can be in flight.
    return out


def packed(x):
    return json.dumps(x, ensure_ascii=False)


def exact_runtime_pids(sid):
    wanted = {os.fsencode(f'LOCAL_OPERATOR_CONFIG_DIR={C}'),
              os.fsencode(f'LOP_MOBILE_CHILD_RESUME={sid}')}
    out = []
    for p in Path('/proc').iterdir():
        if not p.name.isdigit() or int(p.name) < 2:
            continue
        try:
            env = set((p / 'environ').read_bytes().split(b'\0'))
            cmd = (p / 'cmdline').read_bytes().split(b'\0')
        except (ProcessLookupError, FileNotFoundError, PermissionError):
            continue
        if wanted <= env and b'local_operator.session.runtime.process' in cmd:
            out.append(int(p.name))
    return out


def reap(sid):
    for sig, wait in ((signal.SIGTERM, 4), (signal.SIGKILL, 2)):
        active = exact_runtime_pids(sid)
        if not active:
            break
        for pid in active:
            print(f'reap isolated runtime sid={sid} pid={pid} {sig.name}', flush=True)
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                continue
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline and exact_runtime_pids(sid):
            time.sleep(0.1)
    assert not exact_runtime_pids(sid), sid
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if pid == 0:
            return


def scenario(case):
    registry = TeamRegistry(C)
    team_name = f'{NAME}-{case}'
    role = TeamMember(role='reviewer')
    lead = None
    if case == 'unverified':
        lead = AgentRegistry(C).create_agent(AgentEditFields(name='fixture-lead', tags=['role', 'tools:read']))
    team = registry.create_team(TeamEditFields(name=team_name, manager=lead.name if lead else 'manager', members=[role],
                                              instructions=MARKER + '\nNo tool work for this synthetic check.'))
    before = sessions()
    (out, err) = cli('--hosting', 'test', '--model', 'mock', 'exec', '--team', team_name,
                     '--name', f'F4939 {case}', '--tools', 'read', '--run-in', str(R / 'work'),
                     'Fixture setup only. Acknowledge this synthetic history.')
    assert MOCK_REPLY in out + err, 'fixture did not use built-in mock'
    (d,) = sessions() - before
    assert re.fullmatch(r'[a-f0-9]{12}', d.name), d.name
    binding = d / LOCAL_BINDING_NAME
    assert binding.is_file() and binding.stat().st_size > 0, 'no runtime-authored local binding'
    original = rows(d)
    assert any(MARKER in packed(e) for e in original), 'the native attach did not add the team brief'
    assert not any(MASK in packed(e) for e in original), 'seed unexpectedly has a restore notice'
    assert not exact_runtime_pids(d.name), 'seed runtime is not cold'
    if case in ('changed', 'unverified'):
        parent = d
        d = SESSION_DIRS / fork_session(C, parent.name)
        binding = d / LOCAL_BINDING_NAME
        assert (d / FORK_BOUNDARY_NAME).is_file()
        child_binding = json.loads(binding.read_bytes())
        assert child_binding == json.loads((parent / LOCAL_BINDING_NAME).read_bytes())
        assert child_binding['team_identity']['prose_owner_session_id'] == parent.name
        assert rows(d) == original and not exact_runtime_pids(d.name)
        print(f'Native held fork: fork_session(config, {parent.name!r}) -> {d.name}')
    if case == 'changed':
        registry.save_team(team.model_copy(update={'members': []}))
        assert not TeamRegistry(C).get_team_by_name(team_name).members
        print('Mutation: remove the reviewer from the same team with TeamRegistry.save_team')
    elif case == 'unverified':
        assert lead is not None
        AgentRegistry(C).update_agent(lead.id, AgentEditFields(tags=['role', 'tools:read,edit']))
        print('Mutation: edit only the synthetic manager pins from read to read,edit after the recorded attachment')
    else:
        assert len(TeamRegistry(C).get_team_by_name(team_name).members) == 1
    print(f'{case}: sid={d.name}, real team binding and brief confirmed before wake', flush=True)
    before_binding = binding.read_bytes()
    message = f'F4939 {case}: unattended fixture wake. Acknowledge without tools.'
    try:
        armed, _ = cli('wake', 'create', d.name, 'in 2s', message, '--json')
        due = json.loads(armed)['next_due_at']
        assert not exact_runtime_pids(d.name), 'arming started a runtime unexpectedly'
        time.sleep(max(0, due / 1000 - time.time()) + 0.15)
        supervisor_out, supervisor_err = cli('wake', 'serve', '--once', timeout=50)
        assert f'started a runtime for {d.name}' in supervisor_out + supervisor_err
        print('Supervisor started the cold target:', d.name)
        deadline = time.monotonic() + 28
        added = []
        while time.monotonic() < deadline:
            added = rows(d)[len(original):]
            if any(MOCK_REPLY in packed(e) for e in added) and any('wake_prompt' in packed(e) for e in added):
                break
            time.sleep(0.25)
        interesting = []
        notices = []
        for e in added:
            raw = packed(e)
            payload = e.get('payload', {})
            # Only project actual changed surface rows and exact notice text.
            if any(key in raw for key in ('wake_prompt', MOCK_REPLY, MASK, 'system_prefix', 'session-state', 'couldn’t be verified', 'changed and isn’t active')):
                data = {'id': e.get('id'), 'type': e.get('type'), 'payload_type': payload.get('kind'),
                        'custom_type': e.get('custom_type') or payload.get('custom_type'),
                        'role': payload.get('role'), 'mock_reply': MOCK_REPLY in raw,
                        'wake': payload.get('custom_type') == 'wake_prompt', 'brief_marker': MARKER in raw}
                values = []
                def strings(o):
                    if isinstance(o, dict):
                        for v in o.values(): yield from strings(v)
                    elif isinstance(o, list):
                        for v in o: yield from strings(v)
                    elif isinstance(o, str): yield o
                for text in strings(payload):
                    for n in re.findall(r'<attachment-notice>.*?</attachment-notice>', text, re.S):
                        if n not in notices: notices.append(n)
                        values.append(n)
                    if ('changed and isn’t active' in text or 'couldn’t be verified' in text) and MASK not in text:
                        values.append(text[:600])
                    if message in text and len(text) < 500:
                        values.append(text)
                if values: data['observed_text'] = values
                interesting.append(data)
        for e in interesting:
            print('TRANSCRIPT', case, packed(e), flush=True)
        assert any(e['wake'] for e in interesting), f'{case}: no real wake_prompt'
        assert any(e['mock_reply'] for e in interesting), f'{case}: no turn reply after its wake'
        assert bool(notices) == (case != 'intact'), (case, notices)
        if notices:
            assert len(notices) == 1 and f'/team {team_name}' in notices[0], notices
            assert before_binding == binding.read_bytes(), 'a refused attachment gained authority'
        prompt_rows = [e for e in interesting if e['custom_type'] in ('system_prefix', 'system_state') or 'observed_text' in e and any(MASK in t for t in e['observed_text'])]
        assert prompt_rows and all(e['brief_marker'] == (case == 'intact') for e in prompt_rows), prompt_rows
        print(f'VERDICT {case}: wake=1 reply=1 distinct_attachment_notices={len(notices)} brief_in_new_prompt={case == "intact"}', flush=True)
    finally:
        reap(d.name)
    return d.name


if __name__ == '__main__':
    print('Installed module:', installed_file, flush=True)
    assert cli('--version')[0].strip() == 'v0.118.36'
    # These write native configuration in the private store, not the launch user's settings.
    cli('config', 'edit', 'hosting', 'test')
    cli('config', 'edit', 'model_name', 'mock')
    targets = {case: scenario(case) for case in ('intact', 'changed', 'unverified')}
    (R / 'cold-wake-sids.json').write_text(json.dumps(targets) + '\n', encoding='utf-8')
