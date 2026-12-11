import random
import unittest

from bs2.game import Rules, Snake, State, action_mask, from_request, initial_state, step

NO_FOOD = Rules(0, 0)


def state(a, b, food=(), health=(100, 100)):
    return State((Snake(tuple(a), health[0]), Snake(tuple(b), health[1])),
                 frozenset(food), rules=NO_FOOD)


def move(s, a, b):
    return step(s, (a, b), random.Random(1))


class RulesTests(unittest.TestCase):
    def test_head_to_head_tie(self):
        s = state([(3, 5)] * 3, [(5, 5)] * 3)
        end = move(s, 3, 2)
        self.assertEqual(end.result, 0)
        self.assertFalse(any(x.alive for x in end.snakes))

    def test_head_to_head_longer_wins(self):
        end = move(state([(3, 5)] * 4, [(5, 5)] * 3), 3, 2)
        self.assertEqual(end.result, 1)

    def test_food_grows_both_before_head_to_head(self):
        end = move(state([(3, 5)] * 3, [(5, 5)] * 3, [(4, 5)]), 3, 2)
        self.assertEqual([len(x.body) for x in end.snakes], [4, 4])
        self.assertEqual(end.result, 0)
        self.assertFalse(end.food)

    def test_wall_death(self):
        end = move(state([(0, 4)] * 3, [(8, 5)] * 3), 2, 0)
        self.assertEqual(end.result, -1)

    def test_starvation(self):
        end = move(state([(3, 5)] * 3, [(8, 5)] * 3, health=(1, 100)), 0, 0)
        self.assertEqual(end.result, -1)

    def test_last_health_food_saves(self):
        end = move(state([(3, 5)] * 3, [(8, 5)] * 3, [(3, 6)], (1, 100)), 0, 0)
        self.assertFalse(end.terminal)
        self.assertEqual(end.snakes[0].health, 100)
        self.assertEqual(end.snakes[0].body[-2:], ((3, 5), (3, 5)))

    def test_growth_duplicates_moved_tail(self):
        s = state([(3, 5), (2, 5), (1, 5)], [(8, 5)] * 3, [(4, 5)])
        end = move(s, 3, 0)
        self.assertEqual(end.snakes[0].body, ((4, 5), (3, 5), (2, 5), (2, 5)))

    def test_vacated_own_tail_is_safe(self):
        s = state([(3, 3), (3, 2), (2, 2), (2, 3)], [(8, 5)] * 3)
        end = move(s, 2, 0)
        self.assertTrue(end.snakes[0].alive)
        self.assertTrue(action_mask(s, 0)[2])

    def test_stacked_tail_does_not_vacate(self):
        s = state([(3, 3), (3, 2), (2, 2), (2, 3), (2, 3)], [(8, 5)] * 3)
        self.assertFalse(action_mask(s, 0)[2])
        self.assertFalse(move(s, 2, 0).snakes[0].alive)

    def test_opponent_old_tail_vacates_even_when_eating(self):
        s = state([(2, 4), (1, 4), (0, 4)], [(4, 5), (3, 5), (2, 5)], [(5, 5)])
        end = move(s, 0, 3)
        self.assertTrue(end.snakes[0].alive)

    def test_body_collision(self):
        s = state([(3, 4), (2, 4), (1, 4)], [(4, 5), (3, 5), (2, 5), (1, 5)])
        self.assertFalse(move(s, 0, 3).snakes[0].alive)

    def test_collision_with_snake_that_also_self_collides(self):
        s = state([(2, 3)] * 3, [(3, 3), (3, 2), (4, 2), (4, 3), (5, 3)])
        end = move(s, 3, 3)
        self.assertEqual(end.result, 0)

    def test_starved_opponent_body_is_removed_before_collisions(self):
        s = state([(3, 4)] * 3, [(4, 5), (3, 5), (2, 5)], health=(100, 1))
        end = move(s, 0, 3)
        self.assertEqual(end.result, 1)

    def test_food_minimum_and_no_overlap(self):
        s = initial_state(random.Random(2), Rules(100, 5))
        end = step(s, (0, 0), random.Random(3))
        self.assertFalse(end.terminal)
        self.assertEqual(len(end.food), 5)
        self.assertFalse(end.food & {p for sn in end.snakes for p in sn.body})

    def test_random_food_and_deterministic_seed(self):
        s = State((Snake(((2, 2),) * 3), Snake(((8, 8),) * 3)), rules=Rules(100, 0))
        a = step(s, (0, 1), random.Random(3))
        b = step(s, (0, 1), random.Random(3))
        self.assertEqual(a, b)
        self.assertEqual(len(a.food), 1)
        self.assertEqual(s.turn, 0)  # parents remain immutable

    def test_terminal_rejected(self):
        s = move(state([(3, 5)] * 3, [(5, 5)] * 3), 3, 2)
        with self.assertRaises(ValueError):
            move(s, 0, 0)

    def test_mask_does_not_depend_on_opponent_action(self):
        s = state([(3, 5)] * 3, [(5, 5)] * 3)
        self.assertTrue(action_mask(s, 0)[3])


def request():
    def snake(id_, x):
        return {"id": id_, "body": [{"x": x, "y": 5}] * 3, "health": 100}
    own, other = snake("own", 2), snake("other", 8)
    return {"game": {"id": "test", "timeout": 500,
                     "ruleset": {"name": "standard", "settings": {"minimumFood": 2}}},
            "turn": 0, "you": own,
            "board": {"width": 11, "height": 11, "snakes": [other, own],
                      "food": [{"x": 5, "y": 5}], "hazards": []}}


class RequestTests(unittest.TestCase):
    def test_own_perspective_and_rules(self):
        s = from_request(request())
        self.assertEqual(s.snakes[0].head, (2, 5))
        self.assertEqual(s.rules.minimum_food, 2)

    def test_reject_other_board_size(self):
        data = request()
        data["board"]["width"] = 7
        with self.assertRaises(ValueError):
            from_request(data)

    def test_reject_nonstandard_rules(self):
        data = request()
        data["game"]["ruleset"]["name"] = "wrapped"
        with self.assertRaises(ValueError):
            from_request(data)

    def test_lone_survivor_is_terminal(self):
        data = request()
        data["board"]["snakes"] = [data["you"]]
        self.assertEqual(from_request(data).result, 1)
