// Copyright (c) 2020, The Emergent Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// This file is a copy of github.com/emer/envs/v2/saccade/saccade.go: sync changes manually.

package obj3dsac

import (
	"fmt"
	"image"
	"log"
	"math"

	"cogentcore.org/core/math32"
	"cogentcore.org/core/math32/minmax"
	"cogentcore.org/lab/base/randx"
	"cogentcore.org/lab/table"
	"cogentcore.org/lab/tensor"
	"github.com/emer/emergent/v2/env"
)

// Saccade implements saccading logic for generating visual saccades
// around a 2D World plane, with a moving object that must remain
// in view.  Generates the track of the object.
// World size is defined as -1..1 in normalized units.
type Saccade struct {

	// TrajLenRange is the range of trajectory lengths (time steps).
	TrajLenRange minmax.Int

	// FixDurRange is the range of fixation durations.
	FixDurRange minmax.Int

	// RandObjPos randomizes the object position at start of every
	// trajectory: this can be confusing for prediction however.
	RandObjPos bool

	// SacGenMax is the maximum saccade size.
	SacGenMax float32

	// VelGenMax is the maximum object velocity.
	VelGenMax float32

	// ZeroVelP is the probability of zero velocity object motion as a
	// discrete option prior to computing random velocity.
	ZeroVelP float64

	// Margin is the edge around World to not look past.
	Margin float32

	// ViewPct is the size of view as proportion of -1..1 world size.
	ViewPct float32

	// WorldVisSz is the visualization size of world, for debug visualization.
	WorldVisSz image.Point

	// ViewVisSz is the visualization size of view, for debug visualization.
	ViewVisSz image.Point

	// AddRows adds rows to Table for each step (for debugging); else re-use 0.
	AddRows bool

	// Table shows a visualization of the state.
	Table *table.Table

	// WorldTsr is a tensor showing the world position of obj.
	WorldTsr *tensor.Float32 `edit:"-"`

	// EyePosTsr is a tensor showing the eye position.
	EyePosTsr *tensor.Float32 `edit:"-"`

	// SacPlanTsr is a tensor showing the saccade plan.
	SacPlanTsr *tensor.Float32 `edit:"-"`

	// ViewTsr is a tensor showing the view position of obj.
	ViewTsr *tensor.Float32 `edit:"-"`

	// TrajLen is the current trajectory length.
	TrajLen int `edit:"-"`

	// FixDur is the current fixation duration.
	FixDur int `edit:"-"`

	// Tick counts up from 0..TrajLen-1 within the trajectory.
	Tick env.Counter `edit:"-"`

	// SacTick counts ticks within the current fixation.
	SacTick env.Counter `edit:"-"`

	// World is the world range minus margin.
	World minmax.F32 `edit:"-"`

	// View is the view range minus margin.
	View minmax.F32 `edit:"-"`

	// ObjPos is the object position, in world coordinates.
	ObjPos math32.Vector2 `edit:"-"`

	// ObjViewPos is the object position, in view coordinates.
	ObjViewPos math32.Vector2 `edit:"-"`

	// ObjVel is the object velocity, in world coordinates.
	ObjVel math32.Vector2 `edit:"-"`

	// ObjPosNext is the next object position, in world coordinates.
	ObjPosNext math32.Vector2 `edit:"-"`

	// ObjVelNext is the next object velocity, in world coordinates.
	ObjVelNext math32.Vector2 `edit:"-"`

	// EyePos is the eye position, in world coordinates.
	EyePos math32.Vector2 `edit:"-"`

	// SacPlan is the eye movement plan, in world coordinates.
	SacPlan math32.Vector2 `edit:"-"`

	// Saccade is the current trial eye movement, in world coordinates.
	Saccade math32.Vector2 `edit:"-"`

	// NewTraj is true if a new trajectory started on this trial.
	NewTraj bool `edit:"-"`

	// NewSac is true if a new saccade was made on this trial.
	NewSac bool `edit:"-"`

	// NewTrajNext is true if next trial will be a new trajectory.
	NewTrajNext bool `edit:"-"`

	// Rand is the random number generator. Uses the global
	// generator if not set prior to Init.
	Rand randx.Rand `display:"-"`
}

// Defaults sets generic defaults -- use ParamSet to override
func (sc *Saccade) Defaults() {
	sc.TrajLenRange.Set(4, 4)
	sc.FixDurRange.Set(2, 2)
	sc.RandObjPos = false
	sc.SacGenMax = 0.4
	sc.VelGenMax = 0.4
	sc.ZeroVelP = 0
	sc.Margin = 0.1
	sc.ViewPct = 0.5
	sc.WorldVisSz = image.Pt(24, 24)
	sc.ViewVisSz = image.Pt(16, 16)
}

// Init must be called at start prior to generating saccades
func (sc *Saccade) Init() {
	if sc.Rand == nil {
		sc.Rand = randx.NewGlobalRand()
	}
	sc.World.Max = 1 - sc.Margin
	sc.World.Min = -1 + sc.Margin
	sc.View.Max = sc.ViewPct - sc.Margin
	sc.View.Min = -sc.ViewPct + sc.Margin
	if sc.Table == nil {
		sc.Table = table.New("Saccade")
		sc.ConfigTable(sc.Table)
		sc.WorldTsr = tensor.NewFloat32(sc.WorldVisSz.Y, sc.WorldVisSz.X)
		sc.EyePosTsr = tensor.NewFloat32(sc.WorldVisSz.Y, sc.WorldVisSz.X)
		sc.SacPlanTsr = tensor.NewFloat32(sc.WorldVisSz.Y, sc.WorldVisSz.X)
		sc.ViewTsr = tensor.NewFloat32(sc.ViewVisSz.Y, sc.ViewVisSz.X)
	}
	sc.Table.SetNumRows(1)
	sc.Tick.Cur = -1 // will increment to 0
	sc.NextTraj()    // start with a trajectory ready
	sc.Tick.Max = sc.TrajLen
	sc.SacTick.Max = sc.FixDur
	sc.SacTick.Cur = sc.SacTick.Max - 1 // ensure that we saccade next time
}

// ConfigTable configures the given table to hold the saccade state.
func (sc *Saccade) ConfigTable(dt *table.Table) {
	dt.AddStringColumn("TrialName")
	dt.AddIntColumn("Tick")
	dt.AddIntColumn("SacTick")
	dt.AddFloat32Column("World", sc.WorldVisSz.Y, sc.WorldVisSz.X)
	dt.AddFloat32Column("Eye", sc.WorldVisSz.Y, sc.WorldVisSz.X)
	dt.AddFloat32Column("Plan", sc.WorldVisSz.Y, sc.WorldVisSz.X)
	dt.AddFloat32Column("View", sc.ViewVisSz.Y, sc.ViewVisSz.X)
	for _, cn := range Vec2Columns {
		dt.AddFloat32Column(cn, 2)
	}
}

// Vec2Columns are the names of the 2D vector state columns in the Table.
var Vec2Columns = []string{"ObjPos", "ObjViewPos", "ObjVel", "ObjPosNext", "EyePos", "SacPlan", "Saccade"}

// Vec2 returns the 2D vector state variable of given name (see [Vec2Columns]).
func (sc *Saccade) Vec2(name string) math32.Vector2 {
	switch name {
	case "ObjPos":
		return sc.ObjPos
	case "ObjViewPos":
		return sc.ObjViewPos
	case "ObjVel":
		return sc.ObjVel
	case "ObjPosNext":
		return sc.ObjPosNext
	case "EyePos":
		return sc.EyePos
	case "SacPlan":
		return sc.SacPlan
	case "Saccade":
		return sc.Saccade
	}
	return math32.Vector2{}
}

// SetVec2Row sets the X, Y values of v into the given column at row.
func SetVec2Row(dt *table.Table, col string, row int, v math32.Vector2) {
	cl := dt.Column(col)
	cl.SetFloatRow(float64(v.X), row, 0)
	cl.SetFloatRow(float64(v.Y), row, 1)
}

// setPos sets a 1 in tsr at the cell for normalized position (x,y),
// where pos = scale * (p + off) * size.
func setPos(tsr *tensor.Float32, name string, x, y, off, scale float32) {
	tsr.SetZeros()
	sy, sx := tsr.DimSize(0), tsr.DimSize(1)
	opx := int(math.Floor(float64(scale * (x + off) * float32(sx))))
	opy := int(math.Floor(float64(scale * (y + off) * float32(sy))))
	if tsr.Shape().IndexIsValid(opy, opx) {
		tsr.Set(1, opy, opx)
	} else {
		log.Printf("Saccade: %s index invalid: %v\n", name, []int{opy, opx})
	}
}

// WriteToTable writes the current state to the table.
func (sc *Saccade) WriteToTable(dt *table.Table) {
	row := 0
	if sc.AddRows {
		row = dt.NumRows()
	}
	dt.SetNumRows(row + 1)

	nm := fmt.Sprintf("t %d, s %d, x %+4.2f, y %+4.2f", sc.Tick.Cur, sc.SacTick.Cur, sc.ObjPos.X, sc.ObjPos.Y)

	dt.Column("TrialName").SetStringRow(nm, row, 0)
	dt.Column("Tick").SetFloatRow(float64(sc.Tick.Cur), row, 0)
	dt.Column("SacTick").SetFloatRow(float64(sc.SacTick.Cur), row, 0)

	setPos(sc.WorldTsr, "World", sc.ObjPos.X, sc.ObjPos.Y, 1, 0.5)
	vs := 0.5 / sc.ViewPct
	setPos(sc.ViewTsr, "View", sc.ObjViewPos.X, sc.ObjViewPos.Y, sc.ViewPct, vs)
	setPos(sc.EyePosTsr, "EyePos", sc.EyePos.X, sc.EyePos.Y, 1, 0.5)
	setPos(sc.SacPlanTsr, "SacPlan", sc.SacPlan.X, sc.SacPlan.Y, 1, 0.5)

	dt.Column("World").SetRowTensor(sc.WorldTsr, row)
	dt.Column("Eye").SetRowTensor(sc.EyePosTsr, row)
	dt.Column("Plan").SetRowTensor(sc.SacPlanTsr, row)
	dt.Column("View").SetRowTensor(sc.ViewTsr, row)

	for _, cn := range Vec2Columns {
		SetVec2Row(dt, cn, row, sc.Vec2(cn))
	}
}

func (sc *Saccade) LimitVel(vel, start, trials float32) float32 {
	if trials <= 0 {
		return vel
	}
	end := start + vel*trials
	if end > sc.World.Max {
		vel = (sc.World.Max - start) / trials
	} else if end < sc.World.Min {
		vel = (sc.World.Min - start) / trials
	}
	return vel
}

func (sc *Saccade) LimitPos(pos, max float32) float32 {
	if pos > max {
		pos = max
	}
	if pos < -max {
		pos = -max
	}
	return pos
}

func (sc *Saccade) LimitSac(sacDev, start, objPos, objVel, trials float32) float32 {
	objEnd := objPos + objVel*trials
	eyep := start + sacDev
	lowView := eyep + sc.View.Min
	highView := eyep + sc.View.Max
	// do obj_end first then pos so it has stronger constraint
	if objEnd < lowView {
		sacDev += (objEnd - lowView)
	} else if objEnd > highView {
		sacDev += objEnd - highView
	}
	eyep = start + sacDev
	if eyep < sc.World.Min {
		sacDev += sc.World.Min - eyep
	} else if eyep > sc.World.Max {
		sacDev += sc.World.Max - eyep
	}
	eyep = start + sacDev
	lowView = eyep + sc.View.Min
	highView = eyep + sc.View.Max
	if objPos < lowView {
		sacDev += objPos - lowView
	} else if objPos > highView {
		sacDev += objPos - highView
	}
	eyep = start + sacDev
	if eyep < sc.World.Min {
		sacDev += sc.World.Min - eyep
	} else if eyep > sc.World.Max {
		sacDev += sc.World.Max - eyep
	}
	return sacDev
}

// NextTraj computes the next object position and trajectory, at start of a new object sequence
func (sc *Saccade) NextTraj() {
	sc.TrajLen = sc.TrajLenRange.Min + sc.Rand.Intn(sc.TrajLenRange.Range()+1)
	zeroVel := randx.BoolP(sc.ZeroVelP, sc.Rand)
	if sc.RandObjPos {
		// note: resetting object position disrupts predictability..
		sc.ObjPosNext.X = sc.World.Min + sc.Rand.Float32()*sc.World.Range()
		sc.ObjPosNext.Y = sc.World.Min + sc.Rand.Float32()*sc.World.Range()
	}
	if zeroVel {
		sc.ObjVelNext.SetZero()
	} else {
		sc.ObjVelNext.X = -sc.VelGenMax + 2*sc.Rand.Float32()*sc.VelGenMax
		sc.ObjVelNext.Y = -sc.VelGenMax + 2*sc.Rand.Float32()*sc.VelGenMax
		sc.ObjVelNext.X = sc.LimitVel(sc.ObjVelNext.X, sc.ObjPosNext.X, float32(sc.TrajLen))
		sc.ObjVelNext.Y = sc.LimitVel(sc.ObjVelNext.Y, sc.ObjPosNext.Y, float32(sc.TrajLen))
	}
	if sc.RandObjPos {
		sc.SacPlan = sc.ObjPosNext.Sub(sc.EyePos)
	} else {
		sc.ObjPosNext = sc.ObjPos.Add(sc.ObjVelNext)
		sc.SacPlan = sc.ObjPosNext.Sub(sc.EyePos)
	}
	// saccade directly to position of new object at start -- set duration too
	sc.FixDur = sc.FixDurRange.Min + sc.Rand.Intn(sc.FixDurRange.Range()+1)
	sc.SacTick.Cur = sc.SacTick.Max - 1 // ensure that we saccade next time
	sc.NewTrajNext = true
}

// NextSaccade generates next saccade plan
func (sc *Saccade) NextSaccade() {
	sc.FixDur = sc.FixDurRange.Min + sc.Rand.Intn(sc.FixDurRange.Range()+1)
	sc.SacPlan.X = -sc.SacGenMax + 2*sc.Rand.Float32()*sc.SacGenMax
	sc.SacPlan.Y = -sc.SacGenMax + 2*sc.Rand.Float32()*sc.SacGenMax
	sc.SacPlan.X = sc.LimitSac(sc.SacPlan.X, sc.EyePos.X, sc.ObjPosNext.X, sc.ObjVelNext.X, float32(sc.FixDur))
	sc.SacPlan.Y = sc.LimitSac(sc.SacPlan.Y, sc.EyePos.Y, sc.ObjPosNext.Y, sc.ObjVelNext.Y, float32(sc.FixDur))
}

// DoSaccade updates current eye position with planned saccade, resets plan
func (sc *Saccade) DoSaccade() {
	sc.EyePos.X = sc.EyePos.X + sc.SacPlan.X
	sc.EyePos.Y = sc.EyePos.Y + sc.SacPlan.Y
	sc.Saccade.X = sc.SacPlan.X
	sc.Saccade.Y = sc.SacPlan.Y
	sc.SacPlan.X = 0
	sc.SacPlan.Y = 0
}

// DoneSaccade clears saccade state
func (sc *Saccade) DoneSaccade() {
	sc.Saccade.X = 0
	sc.Saccade.Y = 0
}

// Step is primary method to call -- generates next state and
// outputs currents tate to table
func (sc *Saccade) Step() {
	sc.NewTraj = sc.Tick.Incr()
	sc.NewSac = sc.SacTick.Incr()

	if sc.NewTrajNext {
		sc.NewTrajNext = false
	}
	if sc.NewTraj {
		sc.Tick.Max = sc.TrajLen // was computed last time
		sc.ObjVel = sc.ObjVelNext
	}

	if sc.NewSac { // actually move eyes according to plan
		sc.DoSaccade()
		sc.SacTick.Max = sc.FixDur // was computed last time
	} else {
		sc.DoneSaccade()
	}
	// increment state -- next has already been computed
	sc.ObjPos = sc.ObjPosNext
	sc.ObjViewPos = sc.ObjPos.Sub(sc.EyePos)

	// now make new plans

	// if we will exceed traj next time, prepare new trajectory
	if sc.Tick.Cur+1 >= sc.Tick.Max {
		sc.NextTraj()
	} else { // otherwise, move object along and see if we need to plan saccade
		sc.ObjPosNext = sc.ObjPos.Add(sc.ObjVel)
		if sc.SacTick.Cur+1 >= sc.SacTick.Max {
			sc.NextSaccade()
		}
	}

	// write current state to table
	sc.WriteToTable(sc.Table)
}
