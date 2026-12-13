#!/usr/bin/env python3
"""
State-Verified Multi-Step Computer-Use GUI RL Environment.

Uses the exact same element schema as `ComputaCoSceneElement` (`id, role, label, value, checked, active`)
so policies and induced motifs trained here transfer directly to live ComputaCo VMs!

5 Compositional Multi-Step GUI Workflows (with randomized layout order, distractors, and UNSEEN OOD labels):
  1. `crud_app_create`  : fill Title -> fill Body -> click Save/Add (verifies DB state!)
  2. `form_submit`      : fill Email -> toggle Agree checkbox -> click Submit (verifies form state!)
  3. `settings_toggle`  : click Settings tab -> toggle target switch -> click Apply (verifies config state!)
  4. `app_launch_edit`  : click Desktop App icon -> type into editor -> click Save (verifies buffer state!)
  5. `filter_export`    : type filter query -> click Export CSV (verifies exported state!)

Reward is 100% auto-labeled directly from ground-truth environment state (`env.verify_goal_state()`).
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

ROLES = ["button", "input", "textarea", "checkbox", "tab", "icon", "menuitem", "list_item"]
ACTION_TYPES = ["click", "type", "toggle", "done"]


@dataclass
class GuiElement:
    id: str
    role: str
    label: str
    value: str = ""
    checked: bool = False
    active: bool = False
    visible: bool = True


@dataclass
class ComputerUseEnv:
    task_family: str
    instruction: str
    goal_spec: dict[str, Any]
    elements: list[GuiElement]
    state: dict[str, Any] = field(default_factory=dict)
    step_count: int = 0
    max_steps: int = 6
    done: bool = False

    def visible_elements(self) -> list[GuiElement]:
        return [e for e in self.elements if e.visible]

    def step(self, elem_idx: int, action_type: str) -> tuple[float, bool, dict[str, Any]]:
        self.step_count += 1
        vis = self.visible_elements()
        if action_type == "done" or self.step_count >= self.max_steps:
            self.done = True
            ok = self.verify_goal_state()
            return (1.0 if ok else 0.0), True, {"verified": ok, "steps": self.step_count}

        if elem_idx < 0 or elem_idx >= len(vis):
            return -0.05, False, {"invalid": True}

        el = vis[elem_idx]
        # Execute state transition deterministically
        if action_type == "type" and el.role in ("input", "textarea"):
            # Grounded typed text comes from the goal slot bound to this field
            slot_val = self._slot_value_for(el)
            el.value = slot_val
            self.state.setdefault("inputs", {})[el.id] = slot_val
        elif action_type == "toggle" and el.role == "checkbox":
            el.checked = not el.checked
            self.state.setdefault("toggles", {})[el.id] = el.checked
        elif action_type == "click":
            if el.role == "icon":
                self.state["activeApp"] = el.id
                # Reveal the launched app's widgets!
                for w in self.elements:
                    if w.id.startswith(f"{el.id}_"):
                        w.visible = True
            elif el.role == "tab":
                for w in self.elements:
                    if w.role == "tab":
                        w.active = (w.id == el.id)
                self.state["activeTab"] = el.id
                for w in self.elements:
                    if w.id.startswith(f"{el.id}_"):
                        w.visible = True
            elif el.role == "checkbox":
                el.checked = not el.checked
                self.state.setdefault("toggles", {})[el.id] = el.checked
            elif el.role == "button":
                self.state.setdefault("clicked", []).append(el.id)
                if el.id == self.goal_spec.get("submit_id"):
                    self.state["submitted"] = True
                if el.id == self.goal_spec.get("save_id"):
                    self.state["saved"] = True
                if el.id == self.goal_spec.get("export_id"):
                    self.state["exported"] = True

        # Auto-terminate with reward 1.0 as soon as goal state is verified!
        if self.verify_goal_state():
            self.done = True
            return 1.0, True, {"verified": True, "steps": self.step_count}
        return -0.02, False, {"verified": False}

    def _slot_value_for(self, el: GuiElement) -> str:
        slots = self.goal_spec.get("slots") or {}
        if el.id in slots:
            return str(slots[el.id])
        return str(self.goal_spec.get("default_text", "test"))

    def verify_goal_state(self) -> bool:
        """Ground-truth state verifier — zero human labels required!"""
        inputs = self.state.get("inputs") or {}
        toggles = self.state.get("toggles") or {}
        if self.task_family == "crud_app_create":
            return (
                bool(self.state.get("saved"))
                and inputs.get("field_title") == self.goal_spec["slots"]["field_title"]
                and inputs.get("field_body") == self.goal_spec["slots"]["field_body"]
            )
        if self.task_family == "form_submit":
            return (
                bool(self.state.get("submitted"))
                and inputs.get("field_email") == self.goal_spec["slots"]["field_email"]
                and toggles.get("chk_agree") is True
            )
        if self.task_family == "settings_toggle":
            tab_id = self.goal_spec["tab_id"]
            tog_id = self.goal_spec["toggle_id"]
            return (
                self.state.get("activeTab") == tab_id
                and toggles.get(tog_id) is True
                and bool(self.state.get("saved"))
            )
        if self.task_family == "app_launch_edit":
            app_id = self.goal_spec["app_id"]
            ed_id = f"{app_id}_editor"
            return (
                self.state.get("activeApp") == app_id
                and inputs.get(ed_id) == self.goal_spec["slots"][ed_id]
                and bool(self.state.get("saved"))
            )
        if self.task_family == "filter_export":
            return (
                inputs.get("field_filter") == self.goal_spec["slots"]["field_filter"]
                and bool(self.state.get("exported"))
            )
        return False


def sample_computer_use_env(rng: random.Random, *, ood: bool = False) -> ComputerUseEnv:
    """Sample a randomized stateful GUI workflow (OOD uses completely unseen entity/label names!)."""
    family = rng.choice(["crud_app_create", "form_submit", "settings_toggle", "app_launch_edit", "filter_export"])
    distractors = [
        GuiElement("btn_help", "button", "Help Center"),
        GuiElement("btn_cancel", "button", "Cancel"),
        GuiElement("btn_logout", "button", "Sign Out"),
        GuiElement("chk_promo", "checkbox", "Marketing Emails"),
        GuiElement("input_unused", "input", "Coupon Code"),
    ]

    if family == "crud_app_create":
        noun = rng.choice(["Recipe", "Bookmark", "Expense", "Flashcard"]) if ood else rng.choice(["Note", "Todo", "Task", "Memo"])
        t_val = f"My {noun} #{rng.randint(1, 99)}"
        b_val = f"Details for {noun.lower()}"
        elems = [
            GuiElement("field_title", "input", f"{noun} Title"),
            GuiElement("field_body", "textarea", f"{noun} Content"),
            GuiElement("btn_save_item", "button", f"Add {noun}"),
            *rng.sample(distractors, 3),
        ]
        rng.shuffle(elems)
        return ComputerUseEnv(
            task_family=family,
            instruction=f'Create a new {noun.lower()} with title "{t_val}", content "{b_val}", and click Add {noun}',
            goal_spec={"save_id": "btn_save_item", "slots": {"field_title": t_val, "field_body": b_val}},
            elements=elems,
        )

    if family == "form_submit":
        email = rng.choice(["ops@acme.io", "founder@lab.ai"]) if ood else rng.choice(["alice@computaco.ai", "bob@commandagi.com"])
        btn_lbl = rng.choice(["Register Account", "Confirm Order"]) if ood else rng.choice(["Submit Form", "Submit"])
        elems = [
            GuiElement("field_email", "input", "Contact Email"),
            GuiElement("chk_agree", "checkbox", "Agree to Terms"),
            GuiElement("btn_submit", "button", btn_lbl),
            *rng.sample(distractors, 3),
        ]
        rng.shuffle(elems)
        return ComputerUseEnv(
            task_family=family,
            instruction=f'Type "{email}" into Contact Email, check Agree to Terms, and click {btn_lbl}',
            goal_spec={"submit_id": "btn_submit", "slots": {"field_email": email}},
            elements=elems,
        )

    if family == "settings_toggle":
        tab_name = rng.choice(["Privacy", "Telemetry"]) if ood else rng.choice(["Appearance", "Notifications"])
        opt_name = rng.choice(["Zero Retention", "Strict Sandbox"]) if ood else rng.choice(["Dark Mode", "Desktop Alerts"])
        elems = [
            GuiElement("tab_general", "tab", "General", active=True),
            GuiElement("tab_target", "tab", tab_name, active=False),
            GuiElement("tab_target_opt", "checkbox", opt_name, visible=False),
            GuiElement("tab_target_save", "button", "Save Changes", visible=False),
            *rng.sample(distractors, 2),
        ]
        rng.shuffle(elems)
        return ComputerUseEnv(
            task_family=family,
            instruction=f"Open the {tab_name} tab, enable {opt_name}, and click Save Changes",
            goal_spec={"tab_id": "tab_target", "toggle_id": "tab_target_opt", "save_id": "tab_target_save"},
            elements=elems,
        )

    if family == "app_launch_edit":
        app_name = rng.choice(["Markdown Pad", "Code Scratchpad"]) if ood else rng.choice(["Text Editor", "Note Pad"])
        txt = "hello world" if not ood else "verified ood run"
        elems = [
            GuiElement("app_other", "icon", "Calculator"),
            GuiElement("app_target", "icon", app_name),
            GuiElement("app_target_editor", "textarea", f"{app_name} Buffer", visible=False),
            GuiElement("app_target_save", "button", "Save File", visible=False),
            *rng.sample(distractors, 2),
        ]
        rng.shuffle(elems)
        return ComputerUseEnv(
            task_family=family,
            instruction=f'Open {app_name}, type "{txt}", and click Save File',
            goal_spec={"app_id": "app_target", "save_id": "app_target_save", "slots": {"app_target_editor": txt}},
            elements=elems,
        )

    # filter_export
    q_val = rng.choice(["Q4-2026", "urgent"]) if ood else rng.choice(["active", "paid"])
    export_lbl = rng.choice(["Download Report", "Export JSON"]) if ood else rng.choice(["Export CSV", "Export Table"])
    elems = [
        GuiElement("field_filter", "input", "Filter Rows"),
        GuiElement("btn_export", "button", export_lbl),
        *rng.sample(distractors, 3),
    ]
    rng.shuffle(elems)
    return ComputerUseEnv(
        task_family=family,
        instruction=f'Filter by "{q_val}" and click {export_lbl}',
        goal_spec={"export_id": "btn_export", "slots": {"field_filter": q_val}},
        elements=elems,
    )
