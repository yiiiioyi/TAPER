# DEVELOPMENT - NOT SEALED.  TG: the frozen FullCanon (canon_twin.py, HFE5) on libero_goal.  Nothing of the method
# changes; the one generalisation is the destination: libero_object always places into a movable basket, libero_goal
# places onto a movable object (plate, bowl: db = its offset, as the basket) or into / onto a fixture (stove, cabinet,
# rack, drawer: it never moves, db = 0).  The canonical scene is the unperturbed libero_goal scene of the same init
# index (as canon_ref uses the libero_object base tier).
import numpy as np

import canon_twin as CT

MOVABLE = ("akita_black_bowl_1", "plate_1", "wine_bottle_1", "cream_cheese_1")


# Comparison arm, NOT the frozen method: GAP_MIN_M (finger gap above which closed fingers hold something) is 10 mm
# in canon_twin, set on the libero_object objects; a bowl gripped by its rim closes to 8-12 mm (replay of a successful
# BASE episode, put_the_bowl_on_the_plate init 20), so the frozen rule reads the grasp as an empty closure.  "G" arms
# use the empty-closure gap (4 mm) + 2 mm = 6 mm; everything else is the frozen arm.
GAP_MIN = {"HFT5G": 0.006}
for _a, _b in (("HFT5G", "HFT5"),):
    CT.FULL_MODES[_a] = CT.FULL_MODES[_b]
    CT.FULL.add(_a)
    CT.QWARM[_a] = CT.QWARM[_b]
    CT.VARIANTS[_a] = CT.VARIANTS[_b]


class GoalCanon(CT.FullCanon):
    gap_min = None            # None: the frozen GAP_MIN_M

    def _with_gap(self, f, *a, **k):
        if self.gap_min is None:
            return f(*a, **k)
        keep = CT.GAP_MIN_M
        CT.GAP_MIN_M = self.gap_min
        try:
            return f(*a, **k)
        finally:
            CT.GAP_MIN_M = keep

    def observe(self):
        return self._with_gap(super().observe)

    def update(self, step=False):
        return self._with_gap(super().update, step)

    def inject(self, action):
        return self._with_gap(super().inject, action)

    def begin(self, base_bddl, base_state, obj, dest, **k):
        sur = dest if dest is not None else next(n for n in MOVABLE if n != obj)
        r = super().begin(base_bddl, base_state, obj, sur, ref=None, **k)
        if dest is None:
            self.db = np.zeros(3)
            r["db"] = [0.0, 0.0, 0.0]
        r["dest"] = dest
        return r

# libero_goal task -> (object of interest, destination object or None for a fixture); tasks without a movable object
# of interest (open the middle drawer, turn on the stove) are absent: nothing to canonicalise, they run as BASE.
GOAL = {"open_the_top_drawer_and_put_the_bowl_inside": ("akita_black_bowl_1", None),
        "push_the_plate_to_the_front_of_the_stove": ("plate_1", None),
        "put_the_bowl_on_the_plate": ("akita_black_bowl_1", "plate_1"),
        "put_the_bowl_on_the_stove": ("akita_black_bowl_1", None),
        "put_the_bowl_on_top_of_the_cabinet": ("akita_black_bowl_1", None),
        "put_the_cream_cheese_in_the_bowl": ("cream_cheese_1", "akita_black_bowl_1"),
        "put_the_wine_bottle_on_the_rack": ("wine_bottle_1", None),
        "put_the_wine_bottle_on_top_of_the_cabinet": ("wine_bottle_1", None)}
