; Start: blue sits on red at spot_a, green is alone at spot_b.
; Goal:  a tower green-red-blue (bottom to top) on spot_goal, on the far side of the wall.
; spot_c is free on paper, but in the real scene a pole stands right next to it.
(define (problem tower-behind-wall)
  (:domain blocks-with-places)
  (:objects red green blue spot_c spot_a spot_b spot_goal)
  (:init
    (block red) (block green) (block blue)
    (on red spot_a) (on blue red) (on green spot_b)
    (clear blue) (clear green) (clear spot_c) (clear spot_goal)
    (handempty))
  (:goal (and (on green spot_goal) (on red green) (on blue red))))
