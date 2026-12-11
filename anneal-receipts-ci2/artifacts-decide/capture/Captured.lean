-- Copyright 2026 The Fuchsia Authors
--
-- Licensed under a BSD-style license <LICENSE-BSD>, Apache License, Version 2.0
-- <LICENSE-APACHE or https://www.apache.org/licenses/LICENSE-2.0>, or the MIT
-- license <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your option.
-- This file may not be copied, modified, or distributed except according to
-- those terms.

module
prelude
public import Trusted.MirAst

@[expose] public section

namespace Captured

def body_0_blocks_c0 : _root_.List Trusted.MirAst.BasicBlock :=
  [
    ({
      statements := [
        (Trusted.MirAst.StatementKind.storageLive 8),
        (Trusted.MirAst.StatementKind.storageLive 9),
        (Trusted.MirAst.StatementKind.storageLive 10),
        (Trusted.MirAst.StatementKind.assign (Trusted.MirAst.Place.mk 10 []) (Trusted.MirAst.Rvalue.use (Trusted.MirAst.Operand.copy (Trusted.MirAst.Place.mk 1 [])))),
        (Trusted.MirAst.StatementKind.assign (Trusted.MirAst.Place.mk 9 []) (Trusted.MirAst.Rvalue.binaryOp Trusted.MirAst.BinOp.eq (Trusted.MirAst.Operand.move (Trusted.MirAst.Place.mk 10 [])) (Trusted.MirAst.Operand.constant (Trusted.MirAst.ConstOperand.mk (Trusted.MirAst.MirTy.int Trusted.MirAst.IntWidth.i64 true) (Trusted.MirAst.ConstLit.scalar (BitVec.ofNat 128 2))))))
      ],
      terminator := (Trusted.MirAst.TerminatorKind.switchInt
        (Trusted.MirAst.Operand.move (Trusted.MirAst.Place.mk 9 []))
        (Trusted.MirAst.SwitchTargets.mk
          [
            ((BitVec.ofNat 128 0), 4)
          ]
          1)),
      cleanup := false
    } : Trusted.MirAst.BasicBlock),
    ({
      statements := [
        (Trusted.MirAst.StatementKind.storageDead 10),
        (Trusted.MirAst.StatementKind.storageLive 12),
        (Trusted.MirAst.StatementKind.storageLive 13),
        (Trusted.MirAst.StatementKind.storageLive 14),
        (Trusted.MirAst.StatementKind.assign (Trusted.MirAst.Place.mk 14 []) (Trusted.MirAst.Rvalue.use (Trusted.MirAst.Operand.copy (Trusted.MirAst.Place.mk 2 [])))),
        (Trusted.MirAst.StatementKind.assign (Trusted.MirAst.Place.mk 13 []) (Trusted.MirAst.Rvalue.binaryOp Trusted.MirAst.BinOp.eq (Trusted.MirAst.Operand.move (Trusted.MirAst.Place.mk 14 [])) (Trusted.MirAst.Operand.constant (Trusted.MirAst.ConstOperand.mk (Trusted.MirAst.MirTy.int Trusted.MirAst.IntWidth.i64 true) (Trusted.MirAst.ConstLit.scalar (BitVec.ofNat 128 8))))))
      ],
      terminator := (Trusted.MirAst.TerminatorKind.switchInt
        (Trusted.MirAst.Operand.move (Trusted.MirAst.Place.mk 13 []))
        (Trusted.MirAst.SwitchTargets.mk
          [
            ((BitVec.ofNat 128 0), 3)
          ]
          2)),
      cleanup := false
    } : Trusted.MirAst.BasicBlock),
    ({
      statements := [
        (Trusted.MirAst.StatementKind.storageDead 14),
        (Trusted.MirAst.StatementKind.assign (Trusted.MirAst.Place.mk 0 []) (Trusted.MirAst.Rvalue.use (Trusted.MirAst.Operand.constant (Trusted.MirAst.ConstOperand.mk (Trusted.MirAst.MirTy.int Trusted.MirAst.IntWidth.i64 true) (Trusted.MirAst.ConstLit.scalar (BitVec.ofNat 128 0)))))),
        (Trusted.MirAst.StatementKind.storageDead 13),
        (Trusted.MirAst.StatementKind.storageDead 12)
      ],
      terminator := (Trusted.MirAst.TerminatorKind.goto 28),
      cleanup := false
    } : Trusted.MirAst.BasicBlock),
    ({
      statements := [
        (Trusted.MirAst.StatementKind.storageDead 14),
        (Trusted.MirAst.StatementKind.assign (Trusted.MirAst.Place.mk 12 []) (Trusted.MirAst.Rvalue.use (Trusted.MirAst.Operand.constant (Trusted.MirAst.ConstOperand.mk Trusted.MirAst.MirTy.unit Trusted.MirAst.ConstLit.zeroSized)))),
        (Trusted.MirAst.StatementKind.storageDead 13),
        (Trusted.MirAst.StatementKind.storageDead 12),
        (Trusted.MirAst.StatementKind.assign (Trusted.MirAst.Place.mk 0 []) (Trusted.MirAst.Rvalue.use (Trusted.MirAst.Operand.copy (Trusted.MirAst.Place.mk 7 []))))
      ],
      terminator := (Trusted.MirAst.TerminatorKind.goto 28),
      cleanup := false
    } : Trusted.MirAst.BasicBlock),
    ({
      statements := [
        (Trusted.MirAst.StatementKind.storageDead 10),
        (Trusted.MirAst.StatementKind.assign (Trusted.MirAst.Place.mk 8 []) (Trusted.MirAst.Rvalue.use (Trusted.MirAst.Operand.constant (Trusted.MirAst.ConstOperand.mk Trusted.MirAst.MirTy.unit Trusted.MirAst.ConstLit.zeroSized)))),
        (Trusted.MirAst.StatementKind.storageDead 9),
        (Trusted.MirAst.StatementKind.storageDead 8),
        Trusted.MirAst.StatementKind.nop
      ],
      terminator := (Trusted.MirAst.TerminatorKind.switchInt
        (Trusted.MirAst.Operand.copy (Trusted.MirAst.Place.mk 2 []))
        (Trusted.MirAst.SwitchTargets.mk
          [
            ((BitVec.ofNat 128 7), 8),
            ((BitVec.ofNat 128 8), 7),
            ((BitVec.ofNat 128 9), 6)
          ]
          5)),
      cleanup := false
    } : Trusted.MirAst.BasicBlock),
    ({
      statements := [
        (Trusted.MirAst.StatementKind.storageLive 16),
        (Trusted.MirAst.StatementKind.storageLive 17),
        (Trusted.MirAst.StatementKind.storageLive 18),
        (Trusted.MirAst.StatementKind.assign (Trusted.MirAst.Place.mk 18 []) (Trusted.MirAst.Rvalue.use (Trusted.MirAst.Operand.copy (Trusted.MirAst.Place.mk 1 [])))),
        (Trusted.MirAst.StatementKind.assign (Trusted.MirAst.Place.mk 17 []) (Trusted.MirAst.Rvalue.binaryOp Trusted.MirAst.BinOp.eq (Trusted.MirAst.Operand.move (Trusted.MirAst.Place.mk 18 [])) (Trusted.MirAst.Operand.constant (Trusted.MirAst.ConstOperand.mk (Trusted.MirAst.MirTy.int Trusted.MirAst.IntWidth.i64 true) (Trusted.MirAst.ConstLit.scalar (BitVec.ofNat 128 1))))))
      ],
      terminator := (Trusted.MirAst.TerminatorKind.switchInt
        (Trusted.MirAst.Operand.move (Trusted.MirAst.Place.mk 17 []))
        (Trusted.MirAst.SwitchTargets.mk
          [
            ((BitVec.ofNat 128 0), 10)
          ]
          9)),
      cleanup := false
    } : Trusted.MirAst.BasicBlock),
    ({
      statements := [
        (Trusted.MirAst.StatementKind.assign (Trusted.MirAst.Place.mk 0 []) (Trusted.MirAst.Rvalue.use (Trusted.MirAst.Operand.copy (Trusted.MirAst.Place.mk 1 []))))
      ],
      terminator := (Trusted.MirAst.TerminatorKind.goto 29),
      cleanup := false
    } : Trusted.MirAst.BasicBlock),
    ({
      statements := [
        (Trusted.MirAst.StatementKind.assign (Trusted.MirAst.Place.mk 0 []) (Trusted.MirAst.Rvalue.use (Trusted.MirAst.Operand.constant (Trusted.MirAst.ConstOperand.mk (Trusted.MirAst.MirTy.int Trusted.MirAst.IntWidth.i64 true) (Trusted.MirAst.ConstLit.scalar (BitVec.ofNat 128 0))))))
      ],
      terminator := (Trusted.MirAst.TerminatorKind.goto 29),
      cleanup := false
    } : Trusted.MirAst.BasicBlock),
    ({
      statements := [
        (Trusted.MirAst.StatementKind.assign (Trusted.MirAst.Place.mk 0 []) (Trusted.MirAst.Rvalue.use (Trusted.MirAst.Operand.copy (Trusted.MirAst.Place.mk 1 []))))
      ],
      terminator := (Trusted.MirAst.TerminatorKind.goto 29),
      cleanup := false
    } : Trusted.MirAst.BasicBlock),
    ({
      statements := [
        (Trusted.MirAst.StatementKind.storageDead 18),
        (Trusted.MirAst.StatementKind.assign (Trusted.MirAst.Place.mk 0 []) (Trusted.MirAst.Rvalue.use (Trusted.MirAst.Operand.constant (Trusted.MirAst.ConstOperand.mk (Trusted.MirAst.MirTy.int Trusted.MirAst.IntWidth.i64 true) (Trusted.MirAst.ConstLit.scalar (BitVec.ofNat 128 1)))))),
        (Trusted.MirAst.StatementKind.storageDead 17),
        (Trusted.MirAst.StatementKind.storageDead 16)
      ],
      terminator := (Trusted.MirAst.TerminatorKind.goto 29),
      cleanup := false
    } : Trusted.MirAst.BasicBlock),
    ({
      statements := [
        (Trusted.MirAst.StatementKind.storageDead 18),
        (Trusted.MirAst.StatementKind.assign (Trusted.MirAst.Place.mk 16 []) (Trusted.MirAst.Rvalue.use (Trusted.MirAst.Operand.constant (Trusted.MirAst.ConstOperand.mk Trusted.MirAst.MirTy.unit Trusted.MirAst.ConstLit.zeroSized)))),
        (Trusted.MirAst.StatementKind.storageDead 17),
        (Trusted.MirAst.StatementKind.storageDead 16),
        (Trusted.MirAst.StatementKind.storageLive 20),
        Trusted.MirAst.StatementKind.nop
      ],
      terminator := (Trusted.MirAst.TerminatorKind.switchInt
        (Trusted.MirAst.Operand.copy (Trusted.MirAst.Place.mk 2 []))
        (Trusted.MirAst.SwitchTargets.mk
          [
            ((BitVec.ofNat 128 1), 12),
            ((BitVec.ofNat 128 2), 12),
            ((BitVec.ofNat 128 3), 12),
            ((BitVec.ofNat 128 10), 12)
          ]
          11)),
      cleanup := false
    } : Trusted.MirAst.BasicBlock),
    ({
      statements := [
        (Trusted.MirAst.StatementKind.assign (Trusted.MirAst.Place.mk 20 []) (Trusted.MirAst.Rvalue.use (Trusted.MirAst.Operand.constant (Trusted.MirAst.ConstOperand.mk Trusted.MirAst.MirTy.bool (Trusted.MirAst.ConstLit.scalar (BitVec.ofNat 128 0))))))
      ],
      terminator := (Trusted.MirAst.TerminatorKind.goto 13),
      cleanup := false
    } : Trusted.MirAst.BasicBlock),
    ({
      statements := [
        (Trusted.MirAst.StatementKind.assign (Trusted.MirAst.Place.mk 20 []) (Trusted.MirAst.Rvalue.use (Trusted.MirAst.Operand.constant (Trusted.MirAst.ConstOperand.mk Trusted.MirAst.MirTy.bool (Trusted.MirAst.ConstLit.scalar (BitVec.ofNat 128 1))))))
      ],
      terminator := (Trusted.MirAst.TerminatorKind.goto 13),
      cleanup := false
    } : Trusted.MirAst.BasicBlock),
    ({
      statements := [
        (Trusted.MirAst.StatementKind.storageLive 21),
        (Trusted.MirAst.StatementKind.assign (Trusted.MirAst.Place.mk 21 []) (Trusted.MirAst.Rvalue.use (Trusted.MirAst.Operand.copy (Trusted.MirAst.Place.mk 20 []))))
      ],
      terminator := (Trusted.MirAst.TerminatorKind.switchInt
        (Trusted.MirAst.Operand.move (Trusted.MirAst.Place.mk 21 []))
        (Trusted.MirAst.SwitchTargets.mk
          [
            ((BitVec.ofNat 128 0), 26)
          ]
          14)),
      cleanup := false
    } : Trusted.MirAst.BasicBlock),
    ({
      statements := [
        (Trusted.MirAst.StatementKind.storageLive 22),
        (Trusted.MirAst.StatementKind.storageLive 23),
        (Trusted.MirAst.StatementKind.assign (Trusted.MirAst.Place.mk 23 []) (Trusted.MirAst.Rvalue.use (Trusted.MirAst.Operand.copy (Trusted.MirAst.Place.mk 3 [])))),
        (Trusted.MirAst.StatementKind.assign (Trusted.MirAst.Place.mk 22 []) (Trusted.MirAst.Rvalue.binaryOp Trusted.MirAst.BinOp.ge (Trusted.MirAst.Operand.move (Trusted.MirAst.Place.mk 23 [])) (Trusted.MirAst.Operand.constant (Trusted.MirAst.ConstOperand.mk (Trusted.MirAst.MirTy.int Trusted.MirAst.IntWidth.i64 true) (Trusted.MirAst.ConstLit.scalar (BitVec.ofNat 128 0))))))
      ],
      terminator := (Trusted.MirAst.TerminatorKind.switchInt
        (Trusted.MirAst.Operand.move (Trusted.MirAst.Place.mk 22 []))
        (Trusted.MirAst.SwitchTargets.mk
          [
            ((BitVec.ofNat 128 0), 25)
          ]
          15)),
      cleanup := false
    } : Trusted.MirAst.BasicBlock),
    ({
      statements := [
        (Trusted.MirAst.StatementKind.storageDead 23),
        (Trusted.MirAst.StatementKind.storageLive 24),
        (Trusted.MirAst.StatementKind.storageLive 25),
        (Trusted.MirAst.StatementKind.assign (Trusted.MirAst.Place.mk 25 []) (Trusted.MirAst.Rvalue.use (Trusted.MirAst.Operand.copy (Trusted.MirAst.Place.mk 3 [])))),
        (Trusted.MirAst.StatementKind.storageLive 26),
        (Trusted.MirAst.StatementKind.assign (Trusted.MirAst.Place.mk 26 []) (Trusted.MirAst.Rvalue.use (Trusted.MirAst.Operand.copy (Trusted.MirAst.Place.mk 5 [])))),
        (Trusted.MirAst.StatementKind.assign (Trusted.MirAst.Place.mk 24 []) (Trusted.MirAst.Rvalue.binaryOp Trusted.MirAst.BinOp.lt (Trusted.MirAst.Operand.move (Trusted.MirAst.Place.mk 25 [])) (Trusted.MirAst.Operand.move (Trusted.MirAst.Place.mk 26 []))))
      ],
      terminator := (Trusted.MirAst.TerminatorKind.switchInt
        (Trusted.MirAst.Operand.move (Trusted.MirAst.Place.mk 24 []))
        (Trusted.MirAst.SwitchTargets.mk
          [
            ((BitVec.ofNat 128 0), 24)
          ]
          16)),
      cleanup := false
    } : Trusted.MirAst.BasicBlock)
  ]

def body_0_blocks_c1 : _root_.List Trusted.MirAst.BasicBlock :=
  [
    ({
      statements := [
        (Trusted.MirAst.StatementKind.storageDead 26),
        (Trusted.MirAst.StatementKind.storageDead 25),
        (Trusted.MirAst.StatementKind.storageLive 27),
        (Trusted.MirAst.StatementKind.storageLive 28),
        (Trusted.MirAst.StatementKind.assign (Trusted.MirAst.Place.mk 28 []) (Trusted.MirAst.Rvalue.use (Trusted.MirAst.Operand.copy (Trusted.MirAst.Place.mk 6 [])))),
        (Trusted.MirAst.StatementKind.assign (Trusted.MirAst.Place.mk 27 []) (Trusted.MirAst.Rvalue.binaryOp Trusted.MirAst.BinOp.le (Trusted.MirAst.Operand.move (Trusted.MirAst.Place.mk 28 [])) (Trusted.MirAst.Operand.constant (Trusted.MirAst.ConstOperand.mk (Trusted.MirAst.MirTy.int Trusted.MirAst.IntWidth.i64 true) (Trusted.MirAst.ConstLit.scalar (BitVec.ofNat 128 0))))))
      ],
      terminator := (Trusted.MirAst.TerminatorKind.switchInt
        (Trusted.MirAst.Operand.move (Trusted.MirAst.Place.mk 27 []))
        (Trusted.MirAst.SwitchTargets.mk
          [
            ((BitVec.ofNat 128 0), 18)
          ]
          17)),
      cleanup := false
    } : Trusted.MirAst.BasicBlock),
    ({
      statements := [
        (Trusted.MirAst.StatementKind.storageDead 28)
      ],
      terminator := (Trusted.MirAst.TerminatorKind.goto 22),
      cleanup := false
    } : Trusted.MirAst.BasicBlock),
    ({
      statements := [
        (Trusted.MirAst.StatementKind.storageDead 28),
        (Trusted.MirAst.StatementKind.storageLive 29),
        (Trusted.MirAst.StatementKind.storageLive 30),
        (Trusted.MirAst.StatementKind.assign (Trusted.MirAst.Place.mk 30 []) (Trusted.MirAst.Rvalue.use (Trusted.MirAst.Operand.copy (Trusted.MirAst.Place.mk 4 [])))),
        (Trusted.MirAst.StatementKind.assign (Trusted.MirAst.Place.mk 29 []) (Trusted.MirAst.Rvalue.binaryOp Trusted.MirAst.BinOp.lt (Trusted.MirAst.Operand.move (Trusted.MirAst.Place.mk 30 [])) (Trusted.MirAst.Operand.constant (Trusted.MirAst.ConstOperand.mk (Trusted.MirAst.MirTy.int Trusted.MirAst.IntWidth.i64 true) (Trusted.MirAst.ConstLit.scalar (BitVec.ofNat 128 0))))))
      ],
      terminator := (Trusted.MirAst.TerminatorKind.switchInt
        (Trusted.MirAst.Operand.move (Trusted.MirAst.Place.mk 29 []))
        (Trusted.MirAst.SwitchTargets.mk
          [
            ((BitVec.ofNat 128 0), 20)
          ]
          19)),
      cleanup := false
    } : Trusted.MirAst.BasicBlock),
    ({
      statements := [
        (Trusted.MirAst.StatementKind.storageDead 30)
      ],
      terminator := (Trusted.MirAst.TerminatorKind.goto 22),
      cleanup := false
    } : Trusted.MirAst.BasicBlock),
    ({
      statements := [
        (Trusted.MirAst.StatementKind.storageDead 30),
        (Trusted.MirAst.StatementKind.storageLive 31),
        (Trusted.MirAst.StatementKind.storageLive 32),
        (Trusted.MirAst.StatementKind.assign (Trusted.MirAst.Place.mk 32 []) (Trusted.MirAst.Rvalue.use (Trusted.MirAst.Operand.copy (Trusted.MirAst.Place.mk 4 [])))),
        (Trusted.MirAst.StatementKind.storageLive 33),
        (Trusted.MirAst.StatementKind.assign (Trusted.MirAst.Place.mk 33 []) (Trusted.MirAst.Rvalue.use (Trusted.MirAst.Operand.copy (Trusted.MirAst.Place.mk 6 [])))),
        (Trusted.MirAst.StatementKind.assign (Trusted.MirAst.Place.mk 31 []) (Trusted.MirAst.Rvalue.binaryOp Trusted.MirAst.BinOp.lt (Trusted.MirAst.Operand.move (Trusted.MirAst.Place.mk 32 [])) (Trusted.MirAst.Operand.move (Trusted.MirAst.Place.mk 33 []))))
      ],
      terminator := (Trusted.MirAst.TerminatorKind.switchInt
        (Trusted.MirAst.Operand.move (Trusted.MirAst.Place.mk 31 []))
        (Trusted.MirAst.SwitchTargets.mk
          [
            ((BitVec.ofNat 128 0), 23)
          ]
          21)),
      cleanup := false
    } : Trusted.MirAst.BasicBlock),
    ({
      statements := [
        (Trusted.MirAst.StatementKind.storageDead 33),
        (Trusted.MirAst.StatementKind.storageDead 32)
      ],
      terminator := (Trusted.MirAst.TerminatorKind.goto 22),
      cleanup := false
    } : Trusted.MirAst.BasicBlock),
    ({
      statements := [
        (Trusted.MirAst.StatementKind.assign (Trusted.MirAst.Place.mk 0 []) (Trusted.MirAst.Rvalue.use (Trusted.MirAst.Operand.constant (Trusted.MirAst.ConstOperand.mk (Trusted.MirAst.MirTy.int Trusted.MirAst.IntWidth.i64 true) (Trusted.MirAst.ConstLit.scalar (BitVec.ofNat 128 0))))))
      ],
      terminator := (Trusted.MirAst.TerminatorKind.goto 27),
      cleanup := false
    } : Trusted.MirAst.BasicBlock),
    ({
      statements := [
        (Trusted.MirAst.StatementKind.storageDead 33),
        (Trusted.MirAst.StatementKind.storageDead 32)
      ],
      terminator := (Trusted.MirAst.TerminatorKind.goto 26),
      cleanup := false
    } : Trusted.MirAst.BasicBlock),
    ({
      statements := [
        (Trusted.MirAst.StatementKind.storageDead 26),
        (Trusted.MirAst.StatementKind.storageDead 25)
      ],
      terminator := (Trusted.MirAst.TerminatorKind.goto 26),
      cleanup := false
    } : Trusted.MirAst.BasicBlock),
    ({
      statements := [
        (Trusted.MirAst.StatementKind.storageDead 23)
      ],
      terminator := (Trusted.MirAst.TerminatorKind.goto 26),
      cleanup := false
    } : Trusted.MirAst.BasicBlock),
    ({
      statements := [
        (Trusted.MirAst.StatementKind.assign (Trusted.MirAst.Place.mk 0 []) (Trusted.MirAst.Rvalue.use (Trusted.MirAst.Operand.constant (Trusted.MirAst.ConstOperand.mk (Trusted.MirAst.MirTy.int Trusted.MirAst.IntWidth.i64 true) (Trusted.MirAst.ConstLit.scalar (BitVec.ofNat 128 1))))))
      ],
      terminator := (Trusted.MirAst.TerminatorKind.goto 27),
      cleanup := false
    } : Trusted.MirAst.BasicBlock),
    ({
      statements := [
        (Trusted.MirAst.StatementKind.storageDead 31),
        (Trusted.MirAst.StatementKind.storageDead 29),
        (Trusted.MirAst.StatementKind.storageDead 27),
        (Trusted.MirAst.StatementKind.storageDead 24),
        (Trusted.MirAst.StatementKind.storageDead 22),
        (Trusted.MirAst.StatementKind.storageDead 21),
        (Trusted.MirAst.StatementKind.storageDead 20)
      ],
      terminator := (Trusted.MirAst.TerminatorKind.goto 29),
      cleanup := false
    } : Trusted.MirAst.BasicBlock),
    ({
      statements := [
        (Trusted.MirAst.StatementKind.storageDead 9),
        (Trusted.MirAst.StatementKind.storageDead 8)
      ],
      terminator := (Trusted.MirAst.TerminatorKind.goto 29),
      cleanup := false
    } : Trusted.MirAst.BasicBlock),
    ({
      statements := [],
      terminator := Trusted.MirAst.TerminatorKind.return_,
      cleanup := false
    } : Trusted.MirAst.BasicBlock)
  ]

def body_0 : Trusted.MirAst.Body :=
  {
    argumentCount := 7,
    isUnsafe := false,
    locals := (_root_.List.append [
        (Trusted.MirAst.MirTy.int Trusted.MirAst.IntWidth.i64 true),
        (Trusted.MirAst.MirTy.int Trusted.MirAst.IntWidth.i64 true),
        (Trusted.MirAst.MirTy.int Trusted.MirAst.IntWidth.i64 true),
        (Trusted.MirAst.MirTy.int Trusted.MirAst.IntWidth.i64 true),
        (Trusted.MirAst.MirTy.int Trusted.MirAst.IntWidth.i64 true),
        (Trusted.MirAst.MirTy.int Trusted.MirAst.IntWidth.i64 true),
        (Trusted.MirAst.MirTy.int Trusted.MirAst.IntWidth.i64 true),
        (Trusted.MirAst.MirTy.int Trusted.MirAst.IntWidth.i64 true),
        Trusted.MirAst.MirTy.unit,
        Trusted.MirAst.MirTy.bool,
        (Trusted.MirAst.MirTy.int Trusted.MirAst.IntWidth.i64 true),
        Trusted.MirAst.MirTy.never,
        Trusted.MirAst.MirTy.unit,
        Trusted.MirAst.MirTy.bool,
        (Trusted.MirAst.MirTy.int Trusted.MirAst.IntWidth.i64 true),
        Trusted.MirAst.MirTy.never
      ]
      (_root_.List.append [
          Trusted.MirAst.MirTy.unit,
          Trusted.MirAst.MirTy.bool,
          (Trusted.MirAst.MirTy.int Trusted.MirAst.IntWidth.i64 true),
          Trusted.MirAst.MirTy.never,
          Trusted.MirAst.MirTy.bool,
          Trusted.MirAst.MirTy.bool,
          Trusted.MirAst.MirTy.bool,
          (Trusted.MirAst.MirTy.int Trusted.MirAst.IntWidth.i64 true),
          Trusted.MirAst.MirTy.bool,
          (Trusted.MirAst.MirTy.int Trusted.MirAst.IntWidth.i64 true),
          (Trusted.MirAst.MirTy.int Trusted.MirAst.IntWidth.i64 true),
          Trusted.MirAst.MirTy.bool,
          (Trusted.MirAst.MirTy.int Trusted.MirAst.IntWidth.i64 true),
          Trusted.MirAst.MirTy.bool,
          (Trusted.MirAst.MirTy.int Trusted.MirAst.IntWidth.i64 true),
          Trusted.MirAst.MirTy.bool
        ]
        [
          (Trusted.MirAst.MirTy.int Trusted.MirAst.IntWidth.i64 true),
          (Trusted.MirAst.MirTy.int Trusted.MirAst.IntWidth.i64 true)
        ])),
    basicBlocks := (_root_.List.append body_0_blocks_c0
      body_0_blocks_c1),
    identity := (Trusted.MirAst.stringAppend (_root_.String.ofList [(_root_.Char.ofNat 114), (_root_.Char.ofNat 117), (_root_.Char.ofNat 115), (_root_.Char.ofNat 116), (_root_.Char.ofNat 45), (_root_.Char.ofNat 112), (_root_.Char.ofNat 97), (_root_.Char.ofNat 116), (_root_.Char.ofNat 104), (_root_.Char.ofNat 45), (_root_.Char.ofNat 118), (_root_.Char.ofNat 49), (_root_.Char.ofNat 58), (_root_.Char.ofNat 58), (_root_.Char.ofNat 100), (_root_.Char.ofNat 101)])
      (_root_.String.ofList [(_root_.Char.ofNat 99), (_root_.Char.ofNat 105), (_root_.Char.ofNat 100), (_root_.Char.ofNat 101)])),
    isExternal := false,
    abi := Trusted.MirAst.AbiKind.rust
  }

def program : Trusted.MirAst.Program :=
  {
    pointerWidthBits := 64,
    mirProfileVersion := 1,
    scope := Trusted.MirAst.VerificationScope.unit,
    entryDefId := 0,
    bodies := [body_0],
    overflowChecks := false,
    panicStrategy := Trusted.MirAst.PanicStrategy.unwind,
    hasLocalPanicHandler := false
  }

end Captured

end
