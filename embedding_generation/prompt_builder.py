"""Prompt builder for generating natural language descriptions from structured scene information."""

import json
from pathlib import Path
from typing import Dict, Any, List, Optional
from .utils import to_python


class PromptBuilder:
    """Builds natural language prompts from structured scene information."""

    # Simple prompt templates
    # Note: Reference objects don't have colors in the data, so we omit ref_color
    PROMPTS = {
        # No relations - with goal color/attribute
        "no_relation_baseline": "Navigate to the {goal_color} {goal_object}.",

        # No relations - color only (when no category, just attribute)
        "no_relation_color_only": "Navigate to the {goal_color} object.",

        # No relations - object only (no color, no relations)
        "object_only": "Navigate to the {goal_object}.",

        # Single positive relation
        "positive_baseline": "Navigate to the {goal_color} {goal_object} {relation} {ref_object}.",

        # Negation relation
        "negation_baseline": "Navigate to the {goal_object} that is not {ref_attribute}.",

        # Negation relation with position
        "negation_position": "Navigate to the {goal_object} that is not {relation} {ref_object}.",
    }

    REL_MAP = {
        "left_of": "to the left of",
        "right_of": "to the right of",
        "in_front_of": "in front of",
        "behind": "behind",
        "near": "near",
        "on": "on",
        "on_top_of": "on top of",
        "supports": "supports",
        "above": "above",
        "below": "below",
    }

    def __init__(
        self,
        min_conf: float = 0.0,
        include_metric: bool = True,
        include_ids: bool = False,
        relation_filter: str = "both",
        use_natural_language: bool = True,
        scene_prompts_path: Optional[str] = None
    ):
        """
        Initialize the PromptBuilder.

        Args:
            min_conf: Minimum confidence to include a relation.
            include_metric: Not used in simplified version (kept for compatibility).
            include_ids: Not used in simplified version (kept for compatibility).
            relation_filter: 'both' (default), 'negation_only', or 'positive_only' to filter relations.
            use_natural_language: Not used in simplified version (kept for compatibility).
            scene_prompts_path: Path to scene_prompts.json file. If None, looks in default location.
        """
        self.min_conf = float(min_conf)
        self.include_metric = include_metric
        self.include_ids = include_ids
        self.relation_filter = relation_filter
        self.use_natural_language = use_natural_language

        # Load scene prompts template
        self.scene_prompts = self._load_scene_prompts(scene_prompts_path)

    def _load_scene_prompts(self, custom_path: Optional[str] = None) -> Dict[str, Any]:
        """
        Load scene_prompts.json template file.

        Args:
            custom_path: Optional custom path to scene_prompts.json

        Returns:
            Dictionary containing scene prompts templates
        """
        if custom_path:
            path = Path(custom_path)
        else:
            # Default: look for scene_prompts.json in project root
            current_file = Path(__file__)
            project_root = current_file.parent.parent
            path = project_root / "scene_prompts_all.json"

        if not path.exists():
            print(f"Warning: scene_prompts.json not found at {path}. Template-based generation will not work.")
            return {}

        with open(path, 'r') as f:
            return json.load(f)

    @staticmethod
    def _extract_descriptor_from_instance_id(instance_id: str, category: str) -> str:
        """
        Extract a descriptor from instance_id to disambiguate multiple objects.

        Examples:
            SM_Working_Table + category=desk -> "working table"
            SM_Printer_Desk + category=desk -> "printer desk"
            SM_CoffeeTable + category=table -> "coffee table"
            SM_Plant_RightCorner + category=plant -> "right corner plant"
            SM_Door_Left + category=glass_door -> "left glass door"

        Args:
            instance_id: The instance ID (e.g., "SM_Working_Table")
            category: The object category (e.g., "desk")

        Returns:
            Descriptor string (e.g., "working table") or empty string if not needed
        """
        if not instance_id:
            return ""

        # Remove SM_ prefix
        import re
        clean_id = re.sub(r'^SM_', '', instance_id)

        # Split CamelCase and underscores (e.g., "CoffeeTable" -> ["Coffee", "Table"])
        # First add underscore before capitals
        clean_id = re.sub(r'([A-Z])', r'_\1', clean_id).lstrip('_')
        # Now split by underscores
        parts = clean_id.split('_')
        parts_lower = [p.lower() for p in parts if p]
        category_lower = category.lower().replace('_', '').replace(' ', '')

        # If instance_id combined equals category, no descriptor needed
        # E.g., SM_FireExtinguisher with category fire_extinguisher
        combined_parts = ''.join(parts_lower)
        if combined_parts == category_lower:
            return ""

        # If instance_id is just the category (e.g., SM_Chair), no descriptor needed
        if len(parts_lower) == 1 and parts_lower[0] == category_lower:
            return ""

        # Extract descriptor (everything except parts that match the category)
        descriptor_parts = []
        for part in parts_lower:
            # Skip if it matches the category exactly
            if part == category_lower:
                continue
            # Skip if part is the category without underscores
            if part.replace('_', '') == category_lower:
                continue
            # Skip generic terms
            if part in ['sm', '', 'main']:
                continue

            descriptor_parts.append(part)

        # Check if all descriptor parts together form the category
        # This handles compound words like FireExtinguisher -> fire_extinguisher
        if descriptor_parts and ''.join(descriptor_parts) == category_lower:
            return ""

        if descriptor_parts:
            return ' '.join(descriptor_parts)

        return ""

    def __call__(self, info: Dict[str, Any]) -> str:
        """
        Build a natural prompt from the nested info dict using simple templates.
        Handles positive and/or negation relations based on relation_filter setting.

        Args:
            info: Dictionary containing scene information

        Returns:
            Natural language prompt string
        """
        if not isinstance(info, dict) or "info" not in info:
            return ""

        # Handle both nested and direct info structures
        info_level = info["info"]
        if isinstance(info_level, dict) and 'info' in info_level:
            root = info_level['info']  # Double nested: {"info": {"info": {...}}}
        else:
            root = info_level  # Single nested: {"info": {...}}

        tgt = root.get("target", {})
        cat = str(tgt.get("category", "")).strip()
        attrs = tgt.get("attributes", [])
        attrs = [to_python(a) for a in (attrs or [])]

        # Extract goal color and object (use first attribute as color)
        goal_color = attrs[0] if attrs else ""
        goal_object = cat

        # Get and filter relations based on relation_filter setting
        rels = root.get("relations", []) or []

        # Filter relations based on confidence and relation_filter
        positive_rels = []
        negation_rels = []

        for rel in rels:
            conf = float(to_python(rel.get("confidence", 1.0)) or 0.0)
            if conf < self.min_conf:
                continue

            neg = bool(rel.get("negation", False))

            # Apply relation_filter
            if self.relation_filter == "positive_only":
                if not neg:
                    positive_rels.append(rel)
            elif self.relation_filter == "negation_only":
                if neg:
                    negation_rels.append(rel)
            else:  # "both"
                if neg:
                    negation_rels.append(rel)
                else:
                    positive_rels.append(rel)

        # Build prompt based on available relations and relation_filter

        # Priority: negation_only filter uses negations, positive_only uses positives, both prefers positives
        if self.relation_filter == "negation_only" and negation_rels:
            return self._build_negation_prompt(negation_rels[0], goal_object, goal_color)
        elif positive_rels:
            return self._build_positive_prompt(positive_rels[0], goal_object, goal_color)
        elif negation_rels:
            return self._build_negation_prompt(negation_rels[0], goal_object, goal_color)
        else:
            # No relations available
            if goal_color and goal_object:
                return self.PROMPTS["no_relation_baseline"].format(
                    goal_color=goal_color,
                    goal_object=goal_object
                )
            elif goal_color:
                return self.PROMPTS["no_relation_color_only"].format(
                    goal_color=goal_color
                )
            elif goal_object:
                return self.PROMPTS["object_only"].format(
                    goal_object=goal_object
                )
            else:
                return "Navigate to the object."

    def _build_positive_prompt(self, rel: Dict[str, Any], goal_object: str, goal_color: str) -> str:
        """Build a positive relation prompt."""
        reference = rel.get("reference", {}) or {}
        ref_category = str(reference.get("category", "")).strip()
        ref_instance_id = str(reference.get("instance_id", "")).strip()
        relation = str(rel.get("relation", "")).strip()
        relation_phrase = self.REL_MAP.get(relation, relation.replace("_", " "))

        # Extract descriptor from reference instance_id to disambiguate
        ref_descriptor = self._extract_descriptor_from_instance_id(ref_instance_id, ref_category)

        # Build reference object string
        if ref_descriptor:
            ref_object = f"{ref_descriptor} {ref_category}"
        else:
            ref_object = ref_category

        if goal_color and goal_object:
            return self.PROMPTS["positive_baseline"].format(
                goal_color=goal_color,
                goal_object=goal_object,
                relation=relation_phrase,
                ref_object=ref_object
            )
        elif goal_color:
            return f"Navigate to the {goal_color} object {relation_phrase} {ref_object}."
        else:
            return f"Navigate to the {goal_object} {relation_phrase} {ref_object}."

    def _build_negation_prompt(self, rel: Dict[str, Any], goal_object: str, goal_color: str) -> str:
        """Build a negation relation prompt."""
        reference = rel.get("reference", {}) or {}
        ref_category = str(reference.get("category", "")).strip()
        ref_instance_id = str(reference.get("instance_id", "")).strip()
        ref_attrs = reference.get("attributes", [])
        ref_attrs = [to_python(a) for a in (ref_attrs or [])]
        ref_attribute = ref_attrs[0] if ref_attrs else ""

        relation = str(rel.get("relation", "")).strip()
        relation_phrase = self.REL_MAP.get(relation, relation.replace("_", " "))

        # Determine which negation template to use
        # If reference has an attribute (like color), use attribute-based negation
        if ref_attribute:
            return self.PROMPTS["negation_baseline"].format(
                goal_object=goal_object,
                ref_attribute=ref_attribute
            )
        # Otherwise use position-based negation
        else:
            ref_descriptor = self._extract_descriptor_from_instance_id(ref_instance_id, ref_category)
            if ref_descriptor:
                ref_object = f"{ref_descriptor} {ref_category}"
            else:
                ref_object = ref_category

            return self.PROMPTS["negation_position"].format(
                goal_object=goal_object,
                relation=relation_phrase,
                ref_object=ref_object
            )

    def build_template_prompt(self, info: Dict[str, Any], template: str) -> str:
        """
        Build prompt using specific template.

        Args:
            info: Scene information dict
            template: Template name (positive_baseline, no_relation_baseline,
                     no_relation_color_only, object_only, negation_baseline,
                     negation_position)

        Returns:
            Natural language prompt string
        """
        if not isinstance(info, dict) or "info" not in info:
            return ""

        # Parse info structure
        info_level = info["info"]
        root = info_level.get('info', info_level) if isinstance(info_level, dict) else info_level

        tgt = root.get("target", {})
        cat = str(tgt.get("category", "")).strip()
        attrs = tgt.get("attributes", [])
        attrs = [to_python(a) for a in (attrs or [])]

        goal_color = attrs[0] if attrs else ""
        goal_object = cat

        # Template-specific logic
        if template == "object_only":
            return self.PROMPTS["object_only"].format(goal_object=goal_object) if goal_object else "Navigate to the object."

        elif template == "no_relation_color_only":
            return self.PROMPTS["no_relation_color_only"].format(goal_color=goal_color) if goal_color else f"Navigate to the {goal_object}."

        elif template == "no_relation_baseline":
            if goal_color and goal_object:
                return self.PROMPTS["no_relation_baseline"].format(goal_color=goal_color, goal_object=goal_object)
            return self.PROMPTS["object_only"].format(goal_object=goal_object) if goal_object else "Navigate to the object."

        elif template == "positive_baseline":
            # Get positive relations
            rels = [r for r in (root.get("relations", []) or [])
                   if float(to_python(r.get("confidence", 1.0)) or 0.0) >= self.min_conf
                   and not r.get("negation", False)]

            if not rels:
                # Fallback to no_relation_baseline
                if goal_color and goal_object:
                    return self.PROMPTS["no_relation_baseline"].format(goal_color=goal_color, goal_object=goal_object)
                return self.PROMPTS["object_only"].format(goal_object=goal_object) if goal_object else "Navigate to the object."

            # Use first positive relation
            rel = rels[0]
            reference = rel.get("reference", {}) or {}
            ref_category = str(reference.get("category", "")).strip()
            ref_instance_id = str(reference.get("instance_id", "")).strip()
            relation = str(rel.get("relation", "")).strip()
            relation_phrase = self.REL_MAP.get(relation, relation.replace("_", " "))

            ref_descriptor = self._extract_descriptor_from_instance_id(ref_instance_id, ref_category)
            ref_object = f"{ref_descriptor} {ref_category}" if ref_descriptor else ref_category

            if goal_color and goal_object:
                return self.PROMPTS["positive_baseline"].format(
                    goal_color=goal_color, goal_object=goal_object,
                    relation=relation_phrase, ref_object=ref_object)
            return f"Navigate to the {goal_object} {relation_phrase} {ref_object}."

        elif template in ["negation_baseline", "negation_position"]:
            # Get negation relations
            rels = [r for r in (root.get("relations", []) or [])
                   if float(to_python(r.get("confidence", 1.0)) or 0.0) >= self.min_conf
                   and r.get("negation", False)]

            if not rels:
                # Fallback to no_relation_baseline
                if goal_color and goal_object:
                    return self.PROMPTS["no_relation_baseline"].format(goal_color=goal_color, goal_object=goal_object)
                return self.PROMPTS["object_only"].format(goal_object=goal_object) if goal_object else "Navigate to the object."

            # Use first negation relation
            rel = rels[0]
            return self._build_negation_prompt(rel, goal_object, goal_color)

        return "Navigate to the object."

    def build_goal_only_prompt(self, info: Dict[str, Any]) -> str:
        """Legacy method - use build_template_prompt('no_relation_baseline') instead."""
        return self.build_template_prompt(info, "no_relation_baseline")

    def get_all_prompt_variants(self, goal_name: str) -> List[Dict[str, str]]:
        """
        Get all prompt variants for a given goal name from scene_prompts.json.

        Args:
            goal_name: The goal instance ID (e.g., "SM_Chair_Black")

        Returns:
            List of dictionaries with 'variant' and 'prompt' keys.
            Returns empty list if goal_name not found in scene_prompts.

        Example:
            >>> builder = PromptBuilder()
            >>> variants = builder.get_all_prompt_variants("SM_Chair_Black")
            >>> # Returns list of dicts like:
            >>> # [
            >>> #   {"variant": "no_relation_baseline", "prompt": "Navigate to the black chair."},
            >>> #   {"variant": "no_relation_color_only", "prompt": "Navigate to the black object."},
            >>> #   ...
            >>> # ]
        """
        if not self.scene_prompts:
            print("Warning: scene_prompts not loaded. Cannot generate template-based prompts.")
            return []

        if goal_name not in self.scene_prompts:
            print(f"Warning: goal_name '{goal_name}' not found in scene_prompts.json")
            return []

        # Get the first (and typically only) variant set for this goal
        goal_data = self.scene_prompts[goal_name]
        if isinstance(goal_data, list) and len(goal_data) > 0:
            prompt_templates = goal_data[0]
        elif isinstance(goal_data, dict):
            prompt_templates = goal_data
        else:
            print(f"Warning: Unexpected data structure for '{goal_name}' in scene_prompts.json")
            return []

        # Define the order of variants to return
        variant_order = [
            "no_relation_baseline",
            "no_relation_color_only",
            "no_relation_baseline_no_color",
            "positive_baseline_ref1",
            "positive_color_only_ref1",
            "negation",
            "positive_baseline_ref2",
            "positive_color_only_ref2",
            "positive_baseline_combined"
        ]

        variants = []
        for variant_name in variant_order:
            if variant_name in prompt_templates:
                variants.append({
                    "variant": variant_name,
                    "prompt": prompt_templates[variant_name]
                })

        return variants

    def get_prompt_by_variant(self, goal_name: str, variant: str) -> Optional[str]:
        """
        Get a specific prompt variant for a given goal name.

        Args:
            goal_name: The goal instance ID (e.g., "SM_Chair_Black")
            variant: The variant name (e.g., "no_relation_baseline", "negation")

        Returns:
            The prompt string, or None if not found
        """
        if not self.scene_prompts or goal_name not in self.scene_prompts:
            return None

        goal_data = self.scene_prompts[goal_name]
        if isinstance(goal_data, list) and len(goal_data) > 0:
            prompt_templates = goal_data[0]
        elif isinstance(goal_data, dict):
            prompt_templates = goal_data
        else:
            return None

        return prompt_templates.get(variant)
