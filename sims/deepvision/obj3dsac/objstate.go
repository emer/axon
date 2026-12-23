// Copyright (c) 2025, The Emergent Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// This file is a copy of github.com/emer/envs/v2/obj3dsac/objstate.go: sync changes manually.

package obj3dsac

import (
	"path/filepath"
	"strings"

	"cogentcore.org/core/base/errors"
	"cogentcore.org/core/math32"
	"cogentcore.org/core/xyz"
	"cogentcore.org/lab/base/randx"
)

// ObjState is the state for one object being rendered.
type ObjState struct {

	// Obj is the object file, as cat/file.obj.
	Obj string `edit:"-"`

	// Cat is the object category.
	Cat string `edit:"-"`

	// XYsz is the object XY size.
	XYsz float32 `edit:"-"`

	// Zoff is the Z offset based on XYsz and ZOff* params.
	Zoff float32 `edit:"-"`

	// InitRot is the initial euler 3D rotation, in degrees.
	InitRot math32.Vector3 `edit:"-"`

	// RotVel is the 3D rotational velocity (degrees per step).
	RotVel math32.Vector3 `edit:"-"`

	// Rot is the current euler rotation.
	Rot math32.Vector3 `edit:"-"`

	// Group holds the loaded object.
	Group *xyz.Group `display:"-"`
}

// Open loads the given object (cat/file.obj, relative to ob.ObjPath)
// into Group, and initializes the rotation parameters for it.
// The y_rot_mirror category property allows a random 180 degree
// rotation; for a catA-catB pair of categories, both must allow it.
// Any existing children of Group should already have been deleted.
// After all objects are loaded, the caller must call Scene.Rebuild
// and then [ObjState.UpdateSize].
func (os *ObjState) Open(ob *Obj3DSac, obj string) error {
	os.Obj = obj
	os.Cat = strings.Split(obj, "/")[0]
	sc := ob.Scene
	err := errors.Log(sc.OpenObj(filepath.Join(ob.ObjPath(), obj), os.Group))
	ymir := true
	for _, cat := range strings.Split(os.Cat, "-") {
		ymirv, _ := ob.Objs.CatProp(cat, "y_rot_mirror")
		ymir = ymir && ymirv != 0
	}
	yflip := randx.BoolP(.5, ob.Rand)
	if ymir && yflip {
		os.InitRot.Y = 180
	} else {
		os.InitRot.Y = 0
	}
	os.RotVel.Z = -ob.Rot3D.Z + 2*ob.Rot3D.Z*ob.Rand.Float32()
	os.RotVel.Y = -ob.Rot3D.Y + 2*ob.Rot3D.Y*ob.Rand.Float32()
	return err
}

// UpdateSize computes the object size and resulting Z offset,
// which requires that Scene.Rebuild and UpdateMeshBBox have been called.
func (os *ObjState) UpdateSize(ob *Obj3DSac) {
	bb := os.Group.MeshBBox.BBox
	os.XYsz = 0.5 * (bb.Max.X + bb.Max.Y)
	os.Zoff = ob.ZOffScale * (ob.ZOffXYtrg - os.XYsz)
}

// Position puts the object into position according to the saccade state.
func (os *ObjState) Position(ob *Obj3DSac, sac *Saccade) {
	op := math32.Vector3{}
	op.Z += os.Zoff
	op.X += sac.ObjPos.X * ob.XYPosScale
	op.Y += sac.ObjPos.Y * ob.XYPosScale
	os.Group.Pose.Pos = op
	os.Rot = os.InitRot.Add(os.RotVel.MulScalar(float32(sac.Tick.Cur)))
	os.Group.Pose.SetEulerRotation(os.Rot.X, os.Rot.Y, os.Rot.Z)
}

// Hide moves the object out of view, behind the camera.
// (xyz renders all solids regardless of visibility.)
func (os *ObjState) Hide(ob *Obj3DSac) {
	os.Group.Pose.Pos.Set(0, 0, ob.CamPos.Z+1000)
}
