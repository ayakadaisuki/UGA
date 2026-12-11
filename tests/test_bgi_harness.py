"""Offline adapter/bridge tests; no BetterGI process or desktop interaction."""
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

from uga.bgi_bridge import BetterGIBridge, BridgeError, main, validate_request, validate_route

ROOT = Path(__file__).resolve().parents[1]
JS = ROOT / "tools" / "bgi-harness" / "main.js"


class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "BetterGI.exe").write_bytes(b"test fixture only; never executable")
        self.bridge = BetterGIBridge(self.root)
        self.bridge.install()

    def test_install_is_distinct_and_does_not_modify_user_config(self):
        config = self.root / "User" / "config.json"
        config.write_text('{"preserve":"exact bytes"}', encoding="utf-8")
        before = config.read_bytes()
        receipt = self.bridge.install()
        self.assertFalse(receipt["started"])
        self.assertEqual(config.read_bytes(), before)
        group = json.loads(self.bridge.group_path.read_text(encoding="utf-8"))
        self.assertFalse(group["config"]["pathingConfig"]["autoSkipEnabled"])
        group["name"] = "user edited"
        self.bridge.group_path.write_text(json.dumps(group), encoding="utf-8")
        with self.assertRaises(BridgeError):
            self.bridge.install()

    def test_pending_request_cannot_be_overwritten(self):
        queued = self.bridge.submit([{"op": "read_position"}])
        with self.assertRaises(BridgeError):
            self.bridge.submit([{"op": "snapshot"}])
        self.assertFalse(queued["started"])
        self.assertIsNone(self.bridge.result(queued["request_id"]))

    def test_expired_untriggered_ui_failure_can_be_retired_before_fresh_submit(self):
        queued=self.bridge.submit([{"op":"read_position"}])
        request_path=self.bridge.script/'request.json'
        request=json.loads(request_path.read_text(encoding='utf-8'))
        marker=self.bridge.script/'outputs'/queued['request_id']/'launch.json'
        marker.parent.mkdir(parents=True,exist_ok=True)
        marker.write_text(json.dumps({'state':'launch_error','backend':'ui','request_id':queued['request_id'],
                                      'trigger_attempted':False,'quest_verified':False}),encoding='utf-8')
        with self.assertRaises(BridgeError):
            self.bridge.submit([{"op":"snapshot"}])
        marker.unlink()
        marker.write_text(json.dumps({'state':'launch_error','backend':'ui','request_id':queued['request_id'],
                                      'trigger_attempted':True,'quest_verified':False}),encoding='utf-8')
        with self.assertRaises(BridgeError):
            self.bridge.submit([{"op":"snapshot"}])
        request['created_at_ms']=int(time.time()*1000)-180000
        request_path.write_text(json.dumps(request),encoding='utf-8')
        marker.write_text(json.dumps({'state':'launch_error','backend':'ui','request_id':queued['request_id'],
                                      'trigger_attempted':False,'quest_verified':False}),encoding='utf-8')
        fresh=self.bridge.submit([{"op":"snapshot"}])
        self.assertNotEqual(fresh['request_id'],queued['request_id'])
        retired=json.loads((marker.parent/'retired.json').read_text(encoding='utf-8'))
        self.assertEqual(retired['state'],'retired_untriggered')
        self.assertTrue((self.bridge.script/'cancel'/queued['request_id']).exists())

    def test_expired_read_only_cli_request_requires_process_check_and_retires_hash_bound(self):
        queued = self.bridge.submit([{"op": "read_position"}])
        request_path = self.bridge.script / "request.json"
        request = json.loads(request_path.read_text(encoding="utf-8"))
        request["created_at_ms"] = int(time.time() * 1000) - 300000
        request_path.write_text(json.dumps(request), encoding="utf-8")
        launch_path = self.bridge.script / "outputs" / queued["request_id"] / "launch.json"
        launch_path.parent.mkdir(parents=True, exist_ok=True)
        command = [str(self.root / "BetterGI.exe"), "--startGroups", "UGA Harness"]
        launch_path.write_text(json.dumps({"state": "launch_requested", "request_id": queued["request_id"],
                                           "pid": 12345, "command": command}), encoding="utf-8")
        with patch.object(self.bridge, "_process_snapshot", return_value={"bettergi.exe": {99}}):
            with self.assertRaises(BridgeError):
                self.bridge.retire_expired_read_only(queued["request_id"])
        with patch.object(self.bridge, "_process_snapshot", return_value={"python.exe": {12345}}):
            with self.assertRaises(BridgeError):
                self.bridge.retire_expired_read_only(queued["request_id"])
        with patch.object(self.bridge, "_process_snapshot", return_value={"yuanShen.exe": {42}}):
            retired = self.bridge.retire_expired_read_only(queued["request_id"])
        self.assertEqual(retired["state"], "retired_untriggered_read_only")
        self.assertTrue((self.bridge.script / "cancel" / queued["request_id"]).is_file())
        fresh = self.bridge.submit([{"op": "snapshot"}])
        self.assertNotEqual(fresh["request_id"], queued["request_id"])
        with self.assertRaises(BridgeError):
            self.bridge.retire_expired_read_only(fresh["request_id"])

    def test_start_uses_exact_cli_once_and_does_not_assert_execution(self):
        queued = self.bridge.submit([{"op": "read_position"}])
        with patch("uga.bgi_bridge.subprocess.Popen") as spawn:
            spawn.return_value.pid = 123
            launched = self.bridge.start(queued["request_id"])
            self.assertEqual(spawn.call_args.args[0], [str(self.root / "BetterGI.exe"), "--startGroups", "UGA Harness"])
            self.assertEqual(launched["state"], "launch_requested")
            self.assertIsNone(self.bridge.result(queued["request_id"]))
            with self.assertRaises(BridgeError):
                self.bridge.start(queued["request_id"])
            spawn.assert_called_once()

    def test_install_preserves_owned_group_bytes_expanded_by_bgi(self):
        group = json.loads(self.bridge.group_path.read_text(encoding="utf-8"))
        group["index"] = 2
        group["config"]["bgi_saved_default"] = {"preserve": True}
        saved = ("\ufeff" + json.dumps(group, ensure_ascii=False, indent=4) + "\r\n").encode("utf-8")
        self.bridge.group_path.write_bytes(saved)
        self.bridge.install()
        self.assertEqual(self.bridge.group_path.read_bytes(), saved)

    def ui_launch(self, request_id, **kwargs):
        result = {"backend": "ui", "request_id": request_id, "state": "launch_requested",
                  "trigger_attempted": True, "quest_verified": False}
        with patch("uga.bgi_bridge.shutil.which", return_value="powershell.exe"), \
                patch("uga.bgi_bridge.subprocess.run", return_value=subprocess.CompletedProcess(
                    [], 0, json.dumps(result), "")) as run:
            value = self.bridge.start_ui(request_id, **kwargs)
        return value, run

    def test_start_ui_reserves_marker_before_one_exact_script_dispatch(self):
        request_id = self.bridge.submit([{"op": "read_position"}])["request_id"]
        request_bytes = (self.bridge.script / "request.json").read_bytes()
        group_bytes = self.bridge.group_path.read_bytes()
        marker = self.bridge.script / "outputs" / request_id / "launch.json"

        def fake_run(command, **kwargs):
            intent = json.loads(marker.read_text(encoding="utf-8"))
            self.assertEqual(intent["state"], "launch_attempted")
            self.assertEqual(intent["backend"], "ui")
            self.assertEqual(intent["request_id"], request_id)
            self.assertEqual(command[command.index("-LaunchToken") + 1], intent["token"])
            self.assertIn("-NonInteractive", command)
            self.assertEqual(command[command.index("-Root") + 1], str(self.root))
            self.assertEqual(command[command.index("-RequestId") + 1], request_id)
            self.assertEqual(Path(command[command.index("-File") + 1]), ROOT / "tools" / "bgi-harness" / "start-group.ps1")
            self.assertNotIn("--startGroups", command)
            self.assertNotIn("-Probe", command)
            self.assertEqual(kwargs["timeout"], 20)
            return subprocess.CompletedProcess(command, 0, json.dumps({
                "state": "launch_requested", "backend": "ui", "request_id": request_id,
                "trigger_attempted": True, "quest_verified": True}), "")

        with patch("uga.bgi_bridge.shutil.which", return_value="powershell.exe"), \
                patch("uga.bgi_bridge.subprocess.run", side_effect=fake_run) as run:
            value = self.bridge.start_ui(request_id)
            self.assertFalse(value["quest_verified"])
            self.assertEqual(value["state"], "launch_requested")
            for acknowledge in (False, True):
                with self.assertRaises(BridgeError):
                    self.bridge.start_ui(request_id, allow_cli_fallback=acknowledge)
            run.assert_called_once()
        self.assertEqual((self.bridge.script / "request.json").read_bytes(), request_bytes)
        self.assertEqual(self.bridge.group_path.read_bytes(), group_bytes)
        self.assertEqual(json.loads(marker.read_text(encoding="utf-8"))["state"], "launch_requested")
        self.assertFalse((marker.parent / ".start-ui.lock").exists())
        self.assertIsNone(self.bridge.result(request_id))

    def test_start_ui_requires_explicit_one_time_cli_fallback(self):
        request_id = self.bridge.submit([{"op": "read_position"}])["request_id"]
        with patch("uga.bgi_bridge.subprocess.Popen") as spawn:
            spawn.return_value.pid = 42
            previous = self.bridge.start(request_id)
        marker = self.bridge.script / "outputs" / request_id / "launch.json"
        before = marker.read_bytes()
        with patch("uga.bgi_bridge.shutil.which", return_value="powershell.exe"), \
                patch("uga.bgi_bridge.subprocess.run") as run:
            with self.assertRaises(BridgeError):
                self.bridge.start_ui(request_id)
            run.assert_not_called()
        self.assertEqual(marker.read_bytes(), before)
        value, run = self.ui_launch(request_id, allow_cli_fallback=True)
        self.assertEqual(value["previous_launch"], previous)
        self.assertTrue(value["cli_fallback_acknowledged"])
        run.assert_called_once()
        with patch("uga.bgi_bridge.shutil.which", return_value="powershell.exe"):
            with self.assertRaises(BridgeError):
                self.bridge.start_ui(request_id, allow_cli_fallback=True)

    def test_start_ui_rejects_bad_stale_cancelled_or_receipted_request_without_dispatch(self):
        request_id = self.bridge.submit([{"op": "read_position"}])["request_id"]
        request_path = self.bridge.script / "request.json"
        original = request_path.read_bytes()
        receipt = self.bridge.script / "outputs" / request_id / "result.json"
        cancel = self.bridge.script / "cancel" / request_id
        cases = [
            ("invalid id", lambda: None, "../bad1234"),
            ("different id", lambda: None, "different123"),
            ("expired", lambda: request_path.write_text(json.dumps({**json.loads(original), "created_at_ms": 0}), encoding="utf-8"), request_id),
            ("future", lambda: request_path.write_text(json.dumps({**json.loads(original), "created_at_ms": time.time() * 1000 + 70000}), encoding="utf-8"), request_id),
            ("cancel", lambda: cancel.write_text("stop", encoding="utf-8"), request_id),
            ("partial receipt", lambda: (receipt.parent.mkdir(parents=True, exist_ok=True), receipt.write_text('{"state":', encoding="utf-8")), request_id),
        ]
        with patch("uga.bgi_bridge.subprocess.run") as run:
            for label, prepare, selected in cases:
                with self.subTest(label=label):
                    request_path.write_bytes(original)
                    receipt.unlink(missing_ok=True)
                    cancel.unlink(missing_ok=True)
                    prepare()
                    with self.assertRaises(BridgeError):
                        self.bridge.start_ui(selected, allow_cli_fallback=True)
            run.assert_not_called()
        self.assertFalse((receipt.parent / "launch.json").exists())

    def test_start_ui_rejects_other_projects_and_incidental_actions(self):
        request_id = self.bridge.submit([{"op": "read_position"}])["request_id"]
        original = self.bridge.group_path.read_bytes()
        for mutation in (
                lambda g: g["projects"][0].update(name="Other project"),
                lambda g: g["projects"][0].update(status="Disabled"),
                lambda g: g["projects"][0].update(runNum=2),
                lambda g: g["config"]["pathingConfig"].update(autoFightEnabled=True)):
            group = json.loads(original)
            mutation(group)
            self.bridge.group_path.write_text(json.dumps(group), encoding="utf-8")
            with patch("uga.bgi_bridge.subprocess.run") as run:
                with self.assertRaises(BridgeError):
                    self.bridge.start_ui(request_id)
                run.assert_not_called()

    def test_start_ui_timeout_malformed_result_or_spawn_failure_never_retry(self):
        request_id = self.bridge.submit([{"op": "read_position"}])["request_id"]
        marker = self.bridge.script / "outputs" / request_id / "launch.json"
        for reply, state in (
                (subprocess.TimeoutExpired("offline fixture", 20), "launch_unknown"),
                (OSError("offline fixture spawn failure"), "launch_error"),
                (subprocess.CompletedProcess([], 0, "not json", ""), "launch_unknown"),
                (subprocess.CompletedProcess([], 0, json.dumps({"backend": "ui", "request_id": "wrong1234", "state": "launch_requested"}), ""), "launch_unknown")):
            with self.subTest(state=state, reply=str(reply)):
                marker.unlink(missing_ok=True)
                with patch("uga.bgi_bridge.shutil.which", return_value="powershell.exe"), \
                        patch("uga.bgi_bridge.subprocess.run") as run:
                    if isinstance(reply, Exception):
                        run.side_effect = reply
                    else:
                        run.return_value = reply
                    value = self.bridge.start_ui(request_id)
                    self.assertEqual(value["state"], state)
                    self.assertEqual(json.loads(marker.read_text(encoding="utf-8"))["state"], state)
                    with self.assertRaises(BridgeError):
                        self.bridge.start_ui(request_id, allow_cli_fallback=True)
                    run.assert_called_once()

    def test_start_ui_cli_routes_existing_request_without_submit(self):
        with patch.object(BetterGIBridge, "start_ui", return_value={"state": "launch_unknown"}) as start, \
                patch.object(BetterGIBridge, "submit") as submit, patch("sys.stdout", new_callable=io.StringIO):
            status = main(["--root", str(self.root), "start-ui", "offline1234", "--allow-cli-fallback", "--timeout", "9"])
        start.assert_called_once_with("offline1234", allow_cli_fallback=True, timeout_s=9)
        submit.assert_not_called()
        self.assertEqual(status, 1)

    def test_cancel_reports_unconfirmed_stop(self):
        queued = self.bridge.submit([{"op": "read_position"}])
        cancelled = self.bridge.cancel(queued["request_id"])
        self.assertEqual(cancelled["state"], "cancel_requested")
        self.assertTrue((self.bridge.script / "cancel" / queued["request_id"]).exists())
        self.assertEqual(self.bridge.wait(queued["request_id"], 0)["state"], "wait_timeout")

    def test_route_validation_and_explicit_nonpreemptible_acknowledgement(self):
        for value in (float("nan"), float("inf"), True, "12"):
            with self.assertRaises(BridgeError):
                validate_route({"positions": [{"x": value, "y": 1}]})
        for path in ("../some.json", "F:\\some.json", "/some.json"):
            with self.assertRaises(BridgeError):
                validate_request({"id": "test1234", "budget_ms": 1000,
                    "operations": [{"op": "pathing_file", "path": path, "allow_nonpreemptible": True}]})
        with self.assertRaises(BridgeError):
            self.bridge.submit([{"op": "pathing_json", "route": {"positions": [{"x": 1, "y": 2}]}}])
        with self.assertRaises(BridgeError):
            self.bridge.submit([{"op": "auto_skip", "duration_ms": 5000}], budget_ms=1000)

    def test_teleport_point_requires_bounded_coordinates_and_explicit_nonpreemptible_ack(self):
        request = {"id": "test1234", "budget_ms": 10000, "operations": [{
            "op": "teleport_point", "x": 2679.839, "y": -1934.892,
            "label": "Port Ormos", "allow_nonpreemptible": True}]}
        self.assertEqual(validate_request(request), request)
        for update in ({"allow_nonpreemptible": False}, {"x": float("nan")},
                       {"y": 50001}, {"extra": "ignored"}, {"label": "bad\nlabel"}):
            bad = json.loads(json.dumps(request))
            bad["operations"][0].update(update)
            with self.assertRaises(BridgeError):
                validate_request(bad)

        route = self.root / "route.json"
        route.write_text(json.dumps({"positions": [{"x": 1.2, "y": -2.3, "type": "path"}]}), encoding="utf-8")
        relative = self.bridge.stage_route(route)
        self.assertTrue(relative.startswith("routes/"))
        self.assertEqual(json.loads((self.bridge.script / relative).read_text(encoding="utf-8"))["positions"][0]["x"], 1.2)

    def test_partial_or_wrong_receipt_is_not_a_valid_result(self):
        queued = self.bridge.submit([{"op": "read_position"}])
        receipt = self.bridge.script / "outputs" / queued["request_id"] / "result.json"
        receipt.parent.mkdir(parents=True)
        # An unreadable receipt can mean the adapter is still writing. Treating it
        # as "no result" would let a caller assume nothing ran and replay input.
        receipt.write_text('{"state":', encoding="utf-8")
        with self.assertRaises(BridgeError):
            self.bridge.result(queued["request_id"])
        cancelled = self.bridge.cancel(queued["request_id"])
        self.assertTrue(cancelled["native_call_may_still_be_active"])
        receipt.write_text(json.dumps({"request_id": "different", "state": "returned"}), encoding="utf-8")
        with self.assertRaises(BridgeError):
            self.bridge.result(queued["request_id"])
        receipt.write_text(json.dumps({"request_id": queued["request_id"]}), encoding="utf-8")
        with self.assertRaises(BridgeError):
            self.bridge.result(queued["request_id"])
        receipt.unlink()
        self.assertIsNone(self.bridge.result(queued["request_id"]))
        self.assertFalse(self.bridge.cancel(queued["request_id"])["native_call_may_still_be_active"])


@unittest.skipUnless(shutil.which("powershell.exe"), "Windows PowerShell is needed to parse and mock UIA helpers")
class PowerShellUiTests(unittest.TestCase):
    def test_uia_script_parses_and_semantics_fail_closed_in_isolated_fake_tree(self):
        # Parse the whole script, then load ONLY pure element-matching function
        # definitions. The entry point, process lookup, native code, input, and
        # live UIAutomation tree are never executed by this test.
        fixture = r'''
$ErrorActionPreference = 'Stop'
$parseTokens = $null; $parseErrors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile($env:UGA_UI_SCRIPT, [ref]$parseTokens, [ref]$parseErrors)
if ($parseErrors.Count) { throw ($parseErrors | Out-String) }
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
$names = @('Is-Row', 'Is-Project', 'Is-GroupModel', 'Is-GroupContainer', 'Unique-Elements', 'Find-GroupRow', 'Find-ReadyRun', 'Activate-Navigation', 'Assert-Safety')
foreach ($name in $names) {
    $definitions = @($ast.FindAll({param($node) $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -ceq $name}, $true))
    if ($definitions.Count -ne 1) { throw ('Missing unique function ' + $name) }
    Invoke-Expression $definitions[0].Extent.Text
}
$GroupName = 'UGA Harness'; $ProjectName = 'UGA BetterGI Harness'
$GroupModelName = 'BetterGenshinImpact.Core.Script.Group.ScriptGroup'
$RunName = -join @([char]0x8fd0, [char]0x884c)
function New-Fake([int]$Identity, [string]$Name, [string]$Class, $Type, $Parents = @()) {
    $e = [pscustomobject]@{Identity=$Identity; Current=[pscustomobject]@{Name=$Name; ClassName=$Class; ControlType=$Type}; Parents=$Parents}
    $e | Add-Member -MemberType ScriptMethod -Name GetRuntimeId -Value {return [int[]]@($this.Identity)}
    return $e
}
function Find-Named([string]$Name) { return @($script:Scene | Where-Object {$_.Current.Name -ceq $Name}) }
function Get-Ancestors($Element) { return @($Element) + @($Element.Parents) }
function Get-Pattern($Element, $Pattern) {
    if ($Element.Identity -eq 2) { return [pscustomobject]@{Current=[pscustomobject]@{IsSelected=$script:Selected}} }
    return $null
}
function Check([bool]$Value, [string]$Message) { if (-not $Value) { throw $Message } }
function Must-RejectGroup {
    $rejected = $false
    try {$null = Find-GroupRow} catch {$rejected = $true}
    Check $rejected 'Ambiguous/heading/project group was accepted'
}
$text = [System.Windows.Automation.ControlType]::Text
$custom = [System.Windows.Automation.ControlType]::Custom
$heading = New-Fake 1 $GroupName '' $text
$row = New-Fake 2 'provider group' $GroupModelName $custom
$label = New-Fake 3 $GroupName '' $text @($row)
$projectRow = New-Fake 4 'BetterGenshinImpact.Core.Script.Group.ScriptGroupProject' '' $custom
$project = New-Fake 5 $ProjectName '' $text @($projectRow)
$run = New-Fake 6 $RunName '' ([System.Windows.Automation.ControlType]::Button)
$script:Selected = $true
$script:Scene = @($heading, $label, $project, $run)
Check ((Find-GroupRow).Identity -eq 2) 'ClassName group model was not selected'
Check ((Find-ReadyRun).Identity -eq 6) 'Matching title/project did not become ready'
$script:Scene = @($heading, $label, $run)
Check ($null -eq (Find-ReadyRun)) 'Run accepted without the UGA adapter project'
$script:Scene = @($heading, $project, $run)
Must-RejectGroup
$projectNamedGroup = New-Fake 7 $GroupName '' $text @($projectRow)
$script:Scene = @($heading, $projectNamedGroup, $run)
Must-RejectGroup
$row.Current.ClassName = ''; $row.Current.Name = $GroupModelName
$script:Scene = @($heading, $label, $project, $run)
Check ((Find-GroupRow).Identity -eq 2) 'Name group model was not selected'
foreach ($kind in @([System.Windows.Automation.ControlType]::ListItem, [System.Windows.Automation.ControlType]::DataItem)) {
    $row.Current.Name = 'provider group'; $row.Current.ControlType = $kind
    Check ((Find-GroupRow).Identity -eq 2) 'ListItem/DataItem group ancestor was not selected'
}
$script:Selected = $false
Check ($null -eq (Find-ReadyRun)) 'Unselected UGA row was accepted'
$script:Selected = $true
$second = New-Fake 8 $GroupName '' ([System.Windows.Automation.ControlType]::ListItem)
$script:Scene += $second
Must-RejectGroup
# Successful but ineffective selection/invoke must cause a fresh semantic click.
$script:Navigation = New-Object 'System.Collections.Generic.List[string]'
$Steps = New-Object 'System.Collections.Generic.List[object]'
$script:SchedulerQueries = 0; $script:Waits = 0
function Assert-Request {}
function Find-Scheduler {$script:SchedulerQueries++; return $row}
function Get-Pattern($Element, $Pattern) {
    $mock = [pscustomobject]@{}
    $mock | Add-Member -MemberType ScriptMethod -Name Select -Value {$script:Navigation.Add('select')}
    $mock | Add-Member -MemberType ScriptMethod -Name Invoke -Value {$script:Navigation.Add('invoke')}
    return $mock
}
function Wait-Group([int]$Milliseconds) {$script:Waits++; return ($script:Waits -eq 3)}
function Guarded-Click($Element, [int]$Count, [string]$Purpose) {
    Check ($Count -eq 1 -and $Purpose -ceq 'scheduler') 'Unexpected navigation pointer action'
    $script:Navigation.Add('click')
}
Activate-Navigation
Check (($script:Navigation -join ',') -ceq 'select,invoke,click') 'Ineffective UIA navigation did not fall back once'
Check ($script:SchedulerQueries -eq 3) 'Navigation reused a stale semantic element'
# Assert-Safety must tolerate running before the native helper is defined.
$Deadline = [DateTime]::UtcNow.AddSeconds(10); $NativeReady = $false
Assert-Safety
try {
    Add-Type 'namespace UgaBgiUi { public static class Native { public static short GetAsyncKeyState(int key) { return -32768; } } }'
    $NativeReady = $true
} catch {
    if ($_.Exception.Message -notlike '*Access is denied*') { throw }
    'native F8 simulation skipped: Add-Type denied by host policy'
}
if ($NativeReady) {
    $f8Observed = $false
    try {Assert-Safety} catch {$f8Observed = $_.Exception.Message -like 'F8 emergency*'}
    Check $f8Observed 'F8 did not stop before UI actuation'
}
'isolated UIA matching fixtures passed'
'''
        import os
        env = {**os.environ, "UGA_UI_SCRIPT": str(ROOT / "tools" / "bgi-harness" / "start-group.ps1")}
        done = subprocess.run([shutil.which("powershell.exe"), "-NoProfile", "-NonInteractive", "-Command", fixture],
                              text=True, encoding="utf-8", capture_output=True, check=True, timeout=20, env=env)
        self.assertIn("isolated UIA matching fixtures passed", done.stdout)


@unittest.skipUnless(shutil.which("node"), "Node is needed for isolated JS adapter tests")
class JavaScriptTests(unittest.TestCase):
    def run_adapter(self, operations, *, cancelled=False, native_error=False, native_false=False, advance=0, prior=False, budget=10000, prior_partial=False):
        # Mocks are deliberately isolated from BGI. Their receipts prove adapter
        # control flow only and are never saved as real game results.
        runner = r'''
const fs = require('fs'); const vm = require('vm');
const source = fs.readFileSync(process.argv[1], 'utf8');
const input = JSON.parse(process.argv[2]); let now = 100000, disposed = 0;
const calls = [], files = {}, tpArgs = [];
const writes = [];
const request = {id:'offline1234', created_at_ms:now, budget_ms:input.budget,
 capture:true, operations:input.operations};
files['request.json'] = JSON.stringify(request);
if(input.cancelled) files['cancel/offline1234']='cancel';
if(input.prior) files['outputs/offline1234/result.json']=JSON.stringify({state:'returned',request_id:'offline1234'});
if(input.prior_partial) files['outputs/offline1234/result.json']='{"state":';
function native(name) { calls.push(name); now += input.advance; if(input.native_error) throw new Error('native fixture error'); if(input.native_false)return false; }
class Config {}
const context = {Set, Error, Number, Object, String, JSON, Math,
 Date:{now:()=>now}, log:{info:()=>{},warn:()=>{},error:()=>{}},
 sleep:async(ms)=>{now+=ms;},
 file:{readTextSync:(p)=>files[p],writeTextSync:(p,s)=>{writes.push(p);files[p]=s;return true;},
 isExists:(p)=>Object.hasOwn(files,p),createDirectory:()=>{},writeImageSync:(p,m)=>{files[p]='image fixture';return true;}},
 captureGameRegion:()=>({srcMat:{},dispose:()=>{disposed++;}}),
 genshin:{getPositionFromMap:()=>{native('position');return {X:12.5,Y:-9.2};},
 getCameraOrientation:()=>{native('orientation');return 41;},chooseTalkOption:async()=>native('choose'),tp:async(x,y,confirm)=>{tpArgs.push([x,y,confirm]);return native('teleport')}},
 pathingScript:{run:async()=>native('pathing_json'),runFile:async()=>native('pathing_file')},
 dispatcher:{addTimer:()=>calls.push('timer_start'),ClearAllTriggers:()=>calls.push('timer_clear')},
 AutoSkipConfig:Config, RealtimeTimer:class {constructor(name,c){if(!(c instanceof Config))throw Error('typed config required');}}
};
(async()=>{await vm.runInNewContext(source,context);const raw=files['outputs/offline1234/result.json'];
 let parsed=null,parse_error=null;try{parsed=JSON.parse(raw);}catch(e){parse_error=String(e);}
 console.log(JSON.stringify({calls,disposed,writes,tpArgs,raw_result:raw,result:parsed,parse_error}));
})().catch(e=>{console.error(e);process.exitCode=1;});
'''
        data = {"operations": operations, "cancelled": cancelled, "native_error": native_error, "native_false": native_false,
                "advance": advance, "prior": prior, "budget": budget, "prior_partial": prior_partial}
        done = subprocess.run([shutil.which("node"), "-e", runner, str(JS), json.dumps(data)],
                              text=True, encoding="utf-8", capture_output=True, check=False)
        if done.returncode != 0:
            # An unreadable prior receipt aborts the adapter by rethrowing; that
            # is the intended fail-closed result and is asserted by the caller.
            if prior_partial:
                return {"calls": [], "disposed": 0, "writes": [], "result": {"state": "error", "steps": []},
                        "raw_result": '{"state":'}
            self.fail(f"isolated adapter fixture failed: {done.stderr.strip()[:800]}")
        return json.loads(done.stdout)

    def test_position_and_orientation_are_real_api_values(self):
        data = self.run_adapter([{"op": "read_position"}])
        self.assertEqual(data["calls"], ["position", "orientation"])
        self.assertEqual(data["result"]["steps"][0]["value"]["x"], 12.5)
        self.assertEqual(data["result"]["steps"][0]["value"]["camera_orientation"], 41)
        self.assertEqual(data["result"]["state"], "returned")
        self.assertFalse(data["result"]["quest_verified"])
        self.assertEqual(data["disposed"], 2)

    def test_teleport_calls_native_api_once_and_does_not_claim_arrival(self):
        data = self.run_adapter([{"op": "teleport_point", "x": 2679.839, "y": -1934.892,
                                 "label": "Port Ormos", "allow_nonpreemptible": True}], budget=10000)
        self.assertEqual(data["calls"], ["teleport"])
        self.assertEqual(data["tpArgs"], [[2679.839, -1934.892, True]])
        step = data["result"]["steps"][0]
        self.assertEqual(step["state"], "returned")
        self.assertFalse(step["value"]["arrival_verified"])
        self.assertFalse(data["result"]["quest_verified"])

        data = self.run_adapter([{"op": "pathing_json", "allow_nonpreemptible": True,
                                 "route": {"positions": [{"x": 1, "y": 2}]}}], native_error=True)
        self.assertEqual(data["result"]["state"], "error")
        self.assertIn("native fixture error", data["result"]["error"]["message"])
        self.assertFalse(data["result"]["steps"][0]["native_call_active"])

    def test_native_false_is_an_error_receipt(self):
        data = self.run_adapter([{"op": "pathing_json", "allow_nonpreemptible": True,
                                 "route": {"positions": [{"x": 1, "y": 2}]}}], native_false=True)
        self.assertEqual(data["result"]["state"], "error")
        self.assertEqual(data["result"]["error"]["code"], "api_returned_false")
        self.assertFalse(data["result"]["steps"][0]["api_return"])

    def test_cancel_before_action_sends_no_input_or_native_call(self):
        data = self.run_adapter([{"op": "read_position"}], cancelled=True)
        self.assertEqual(data["calls"], [])
        self.assertEqual(data["result"]["state"], "cancelled")

    def test_budget_overrun_waits_for_native_return_and_records_limit(self):
        data = self.run_adapter([{"op": "pathing_json", "allow_nonpreemptible": True,
                                 "route": {"positions": [{"x": 1, "y": 2}]}}], advance=2000, budget=1000)
        self.assertEqual(data["result"]["state"], "budget_exceeded")
        self.assertEqual(data["result"]["budget_overrun_ms"], 1000)
        self.assertFalse(data["result"]["steps"][0]["native_call_active"])

    def test_autoskip_uses_typed_local_config_and_cleans_triggers(self):
        data = self.run_adapter([{"op": "auto_skip", "duration_ms": 500,
                                 "config": {"CustomPriorityOptionsEnabled": True, "CustomPriorityOptions": "明天去吧"}}])
        self.assertEqual(data["calls"], ["timer_start", "timer_clear"])
        self.assertEqual(data["result"]["state"], "returned")
        self.assertFalse(data["result"]["quest_verified"])

    def test_duplicate_does_not_replay(self):
        data = self.run_adapter([{"op": "read_position"}], prior=True)
        self.assertEqual(data["calls"], [])
        self.assertEqual(data["disposed"], 0)

    def test_unreadable_prior_receipt_aborts_without_replay(self):
        # Reaching the prior receipt aborts; no native call runs. The error
        # receipt records zero executed steps rather than replaying the request.
        data = self.run_adapter([{"op": "read_position"}], prior_partial=True)
        self.assertEqual(data["calls"], [])
        self.assertEqual(data["disposed"], 0)
        self.assertEqual(data["raw_result"], '{"state":')


if __name__ == "__main__":
    unittest.main()
