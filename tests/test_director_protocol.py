"""Offline admission tests: malformed proposals never become game controls."""
from dataclasses import FrozenInstanceError
import json
import unittest

from uga.director_protocol import (ACTIONS, MAX_DECISION_CHARS, DirectorControl,
                                   DirectorDecision, DirectorProtocolError,
                                   decision_schema, parse_decision, strict_json,
                                   validate_decision)


def proposal(action="observe", **changes):
    result = {"action": action, "assessment": "前方道路可见", "evidence": "当前画面中央有石路",
              "confidence": .75, "reason": "先验证道路方向", "task": None, "controls": [],
              "destination": None, "interaction": None, "expected": "道路入口位于画面中央",
              "max_steps": None}
    if action == "navigate":
        result.update(task="走到石路入口", max_steps=4)
    elif action == "consult":
        result.update(task="查阅石路导航的停机条件")
    elif action == "direct":
        result.update(controls=[{"op": "walk", "keys": ["w"], "seconds": .2}])
    elif action == "teleport":
        result.update(destination="harbor")
    elif action == "interact":
        result.update(interaction="talk-guide")
    result.update(changes)
    return result


class DecisionTests(unittest.TestCase):
    def test_every_action_has_one_exact_shape(self):
        for action in ACTIONS:
            with self.subTest(action=action):
                raw = proposal(action)
                decision = parse_decision(json.dumps(raw), destinations={"harbor": object()},
                                          interactions={"talk-guide": object()})
                self.assertIsInstance(decision, DirectorDecision)
                self.assertEqual(decision.action, action)
                self.assertEqual(decision.to_dict(), raw)
                self.assertEqual(decision.as_dict(), raw)

    def test_all_fields_are_required_and_extra_fields_rejected(self):
        for field in proposal():
            raw = proposal()
            del raw[field]
            with self.subTest(missing=field), self.assertRaises(DirectorProtocolError):
                validate_decision(raw)
        for field in ("success", "done", "shell", "mouse", "attack", "decision"):
            with self.subTest(extra=field), self.assertRaises(DirectorProtocolError):
                validate_decision(proposal(**{field: "forbidden"}))
        for action in ([], {}, True, "attack", "shell", "NAVIGATE", " navigate"):
            with self.subTest(action=action), self.assertRaises(DirectorProtocolError):
                validate_decision(proposal(action=action))

    def test_actions_reject_irrelevant_parameters(self):
        for action in ACTIONS:
            invalid = []
            if action not in {"navigate", "consult"}:
                invalid.append({"task": "go"})
            if action != "navigate":
                invalid.append({"max_steps": 1})
            if action != "direct":
                invalid.append({"controls": [{"op": "walk", "keys": ["w"], "seconds": .1}]})
            if action != "teleport":
                invalid.append({"destination": "harbor"})
            if action != "interact":
                invalid.append({"interaction": "talk-guide"})
            for change in invalid:
                with self.subTest(action=action, change=change), self.assertRaises(DirectorProtocolError):
                    validate_decision(proposal(action, **change), destinations=["harbor"], interactions=["talk-guide"])

    def test_navigate_integer_step_budget_and_short_goal(self):
        for budget in (1, 40):
            self.assertEqual(validate_decision(proposal("navigate", max_steps=budget)).max_steps, budget)
        for budget in (0, 41, 1.0, True, False, None, "4", float("nan"), float("inf")):
            with self.subTest(budget=budget), self.assertRaises(DirectorProtocolError):
                validate_decision(proposal("navigate", max_steps=budget))
        for task in (None, "", "  ", [], "a" * 257):
            with self.subTest(task=task), self.assertRaises(DirectorProtocolError):
                validate_decision(proposal("navigate", task=task))

    def test_consult_is_read_only_with_query_and_no_step_budget(self):
        decision = validate_decision(proposal("consult"))
        self.assertTrue(decision.task)
        self.assertEqual(decision.controls, ())
        self.assertIsNone(decision.max_steps)
        for change in ({"task": None}, {"task": " "}, {"max_steps": 1}, {"interaction": "talk-guide"}):
            with self.subTest(change=change), self.assertRaises(DirectorProtocolError):
                validate_decision(proposal("consult", **change), interactions=["talk-guide"])

    def test_registered_ids_are_required_not_names_or_coordinates(self):
        for action, field, registry in (("teleport", "destination", "destinations"),
                                         ("interact", "interaction", "interactions")):
            for invalid in (None, "unregistered", "", {"x": 10, "y": 20}, "rm -rf /", "任意名字"):
                with self.subTest(action=action, invalid=invalid), self.assertRaises(DirectorProtocolError):
                    validate_decision(proposal(action, **{field: invalid}), **{registry: ["registered"]})
            with self.assertRaises(DirectorProtocolError):
                validate_decision(proposal(action))
        for registry in ("harbor", None, ["harbor", "harbor"], [True], ["bad/id"], ["id"] * 257):
            with self.subTest(registry=registry), self.assertRaises(DirectorProtocolError):
                validate_decision(proposal(), destinations=registry)

    def test_confidence_is_finite_numeric_not_boolean(self):
        for value in (0, 1, .125):
            self.assertEqual(validate_decision(proposal(confidence=value)).confidence, value)
        for value in (True, False, None, "0.5", -.001, 1.001, float("nan"), float("inf"), -float("inf"), 10**1000):
            with self.subTest(value=repr(value)[:20]), self.assertRaises(DirectorProtocolError):
                validate_decision(proposal(confidence=value))

    def test_evidence_and_stopping_condition_cannot_be_missing_or_empty(self):
        for field in ("assessment", "evidence", "reason", "expected"):
            for value in (None, [], "", "  ", "bad\x00text", "bad\x1btext", "bad\udffftext"):
                with self.subTest(field=field, value=repr(value)), self.assertRaises(DirectorProtocolError):
                    validate_decision(proposal(**{field: value}))
        with self.assertRaises(DirectorProtocolError):
            validate_decision(proposal(evidence="a" * 1025))

    def test_checkpoint_is_a_proposal_without_success_semantics(self):
        decision = validate_decision(proposal("checkpoint", assessment="已完成", confidence=1))
        self.assertEqual(decision.action, "checkpoint")
        self.assertFalse(hasattr(decision, "success"))
        self.assertFalse(hasattr(decision, "done"))
        self.assertEqual(decision.controls, ())
        with self.assertRaises(FrozenInstanceError):
            decision.action = "direct"

    def test_revalidation_checks_current_registry(self):
        old = validate_decision(proposal("teleport"), destinations=["harbor"])
        self.assertEqual(validate_decision(old, destinations={"harbor": "description"}), old)
        with self.assertRaises(DirectorProtocolError):
            validate_decision(old, destinations=["mountain"])


class ControlTests(unittest.TestCase):
    def admit(self, *controls):
        return validate_decision(proposal("direct", controls=list(controls)))

    def test_three_primitives_with_inclusive_bounds(self):
        controls = [{"op": "walk", "keys": ["w", "a"], "seconds": .05},
                    {"op": "look", "dx": -900, "dy": 450, "seconds": .5},
                    {"op": "jump_forward", "seconds": 1, "jump_seconds": .2}]
        decision = self.admit(*controls)
        self.assertEqual(decision.to_dict()["controls"], controls)
        self.assertEqual(decision.controls[0]["keys"], ["w", "a"])
        self.assertEqual(decision.controls[1].dx, -900)
        self.assertEqual(decision.controls[1].get("dy"), 450)
        self.assertEqual(dict(decision.controls[2]), controls[2])
        decision.to_dict()["controls"][0]["keys"].append("f")
        self.assertEqual(decision.controls[0].walk_keys, ("w", "a"))
        with self.assertRaises(FrozenInstanceError):
            decision.controls[0].seconds = 100

    def test_controls_must_be_nonempty_array_of_at_most_three(self):
        walk = {"op": "walk", "keys": ["w"], "seconds": .1}
        for controls in ([], [walk] * 4, None, {}, "walk", (walk,)):
            with self.subTest(controls=controls), self.assertRaises(DirectorProtocolError):
                validate_decision(proposal("direct", controls=controls))
        for controls in (None, {}, (), ""):
            with self.assertRaises(DirectorProtocolError):
                validate_decision(proposal(controls=controls))

    def test_other_operations_keys_and_extra_fields_cannot_cross_boundary(self):
        for op in ("shell", "click", "attack", "hold", "tap", "scroll", "walk; rm", [], None):
            with self.subTest(op=op), self.assertRaises(DirectorProtocolError):
                self.admit({"op": op, "seconds": .1})
        for keys in ([], ["W"], ["space"], ["f"], ["LB"], ["shift"], ["ctrl"], [True], ["w", "w"], "w", ("w",)):
            with self.subTest(keys=keys), self.assertRaises(DirectorProtocolError):
                self.admit({"op": "walk", "keys": keys, "seconds": .1})
        for control in ({"op": "walk", "keys": ["w"], "seconds": .1, "attack": True},
                        {"op": "look", "dx": 1, "dy": 0, "seconds": .1, "keys": []},
                        {"op": "jump_forward", "seconds": .2, "jump_seconds": .1, "key": "space"},
                        {"op": "look", "dx": 1, "seconds": .1}):
            with self.subTest(control=control), self.assertRaises(DirectorProtocolError):
                self.admit(control)

    def test_numeric_limits_boolean_and_nonfinite_rejection_for_every_primitive(self):
        examples = [{"op": "walk", "keys": ["w"], "seconds": .2},
                    {"op": "look", "dx": 1, "dy": 0, "seconds": .2},
                    {"op": "jump_forward", "seconds": .3, "jump_seconds": .1}]
        for example in examples:
            numeric = [key for key in example if key not in {"op", "keys"}]
            for field in numeric:
                for value in (True, False, float("nan"), float("inf"), -float("inf"), "1", None):
                    with self.subTest(op=example["op"], field=field, value=value), self.assertRaises(DirectorProtocolError):
                        self.admit({**example, field: value})
        out_of_bounds = [{"op": "walk", "keys": ["w"], "seconds": .049},
                         {"op": "walk", "keys": ["w"], "seconds": 1.001},
                         {"op": "look", "dx": 901, "dy": 0, "seconds": .1},
                         {"op": "look", "dx": 1, "dy": -451, "seconds": .1},
                         {"op": "look", "dx": 1.0, "dy": 0, "seconds": .1},
                         {"op": "look", "dx": 1, "dy": 0, "seconds": .501},
                         {"op": "jump_forward", "seconds": .099, "jump_seconds": .05},
                         {"op": "jump_forward", "seconds": .1, "jump_seconds": .2},
                         {"op": "jump_forward", "seconds": .3, "jump_seconds": .201},
                         {"op": "jump_forward", "seconds": .3, "jump_seconds": .049}]
        for control in out_of_bounds:
            with self.subTest(control=control), self.assertRaises(DirectorProtocolError):
                self.admit(control)

    def test_programmatic_construction_enforces_primitive_and_decision_bounds(self):
        with self.assertRaises(DirectorProtocolError):
            DirectorControl("look", .1, dx=True, dy=0)
        with self.assertRaises(DirectorProtocolError):
            DirectorControl("walk", .1, walk_keys=("w",), jump_seconds=.1)
        raw = proposal()
        raw["controls"] = ()
        raw["confidence"] = True
        with self.assertRaises(DirectorProtocolError):
            DirectorDecision(**raw)


class WireTests(unittest.TestCase):
    def test_plain_and_single_fenced_json_only(self):
        raw = json.dumps(proposal(), ensure_ascii=False)
        for text in (raw, " \n" + raw + "\t", "```json\n" + raw + "\n```", "```\n" + raw + "\n```", "```JSON\r\n" + raw + "\r\n```"):
            with self.subTest(text=text[:12]):
                self.assertEqual(parse_decision(text).action, "observe")
        for text in ("explanation\n" + raw, raw + " extra", raw + raw, "[" + raw + "]",
                     '{"decision":' + raw + "}", "```json\n" + raw, "```json\n" + raw + "\n```\nprose",
                     "prose\n```json\n" + raw + "\n```", "```json\n" + raw + "\n```\n```json\n" + raw + "\n```",
                     "\ufeff" + raw, raw + "\x00"):
            with self.subTest(text=text[:20]), self.assertRaises(DirectorProtocolError):
                parse_decision(text)

    def test_duplicate_json_fields_rejected_at_every_depth(self):
        text = json.dumps(proposal())
        with self.assertRaises(DirectorProtocolError):
            parse_decision(text.replace('"confidence": 0.75', '"confidence": 0.75, "confidence": 0.8'))
        text = json.dumps(proposal("direct"))
        with self.assertRaises(DirectorProtocolError):
            parse_decision(text.replace('"seconds": 0.2', '"seconds": 0.2, "seconds": 0.3'))
        with self.assertRaises(DirectorProtocolError):
            strict_json('{"action": 1, "actio\\u006e": 2}')

    def test_nonfinite_literals_and_exponent_overflow_rejected(self):
        for literal in ("NaN", "Infinity", "-Infinity", "1e9999", "-1e9999"):
            with self.subTest(literal=literal), self.assertRaises(DirectorProtocolError):
                parse_decision(json.dumps(proposal()).replace("0.75", literal))
            with self.assertRaises(DirectorProtocolError):
                strict_json('{"unrelated":' + literal + "}")

    def test_bounded_text_strict_encoding_and_no_json_recovery(self):
        for text in (None, {}, b"\xff", " " * (MAX_DECISION_CHARS + 1), b" " * (MAX_DECISION_CHARS + 1), "{" * 2000):
            with self.subTest(kind=type(text).__name__), self.assertRaises(DirectorProtocolError):
                parse_decision(text)
        self.assertEqual(parse_decision(json.dumps(proposal()).encode()).action, "observe")

    def test_schema_includes_exact_fields_dynamic_registries_and_consult(self):
        schema = decision_schema(destinations=["harbor"], interactions=["talk-guide"])
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(set(schema["required"]), set(proposal()))
        self.assertEqual(set(schema["properties"]["action"]["enum"]), ACTIONS)
        alternatives = {item["properties"]["action"]["const"]: item["properties"] for item in schema["oneOf"]}
        self.assertEqual(alternatives["teleport"]["destination"]["enum"], ["harbor"])
        self.assertEqual(alternatives["interact"]["interaction"]["enum"], ["talk-guide"])
        self.assertEqual(alternatives["consult"]["task"], {"type": "string"})
        self.assertEqual(alternatives["consult"]["max_steps"], {"type": "null"})


if __name__ == "__main__":
    unittest.main()
