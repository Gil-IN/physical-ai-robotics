; Blocks world with places: a block sits either on another block or on a named spot of the table.
; The planner sees only these symbols. It knows nothing about walls, poles or arm reach.
(define (domain blocks-with-places)
  (:requirements :strips)
  (:predicates
    (block ?b)            ; ?b is a cube
    (on ?b ?x)            ; cube ?b rests on ?x (a cube or a table spot)
    (clear ?x)            ; nothing rests on ?x
    (holding ?b)          ; the gripper holds ?b
    (handempty))

  (:action pick
    :parameters (?b ?from)
    :precondition (and (block ?b) (on ?b ?from) (clear ?b) (handempty))
    :effect (and (holding ?b) (clear ?from)
                 (not (on ?b ?from)) (not (clear ?b)) (not (handempty))))

  (:action place
    :parameters (?b ?to)
    :precondition (and (holding ?b) (clear ?to))
    :effect (and (on ?b ?to) (clear ?b) (handempty)
                 (not (holding ?b)) (not (clear ?to)))))
