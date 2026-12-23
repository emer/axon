// Copyright (c) 2020, The Emergent Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// This file is a copy of github.com/emer/envs/v2/obj3d/obj3d.go: sync changes manually.

package obj3dsac

import (
	"embed"
	"fmt"
	"io/fs"
	"log"
	"path/filepath"
	"slices"
	"strings"

	"cogentcore.org/core/base/errors"
	"cogentcore.org/core/base/fsx"
	"cogentcore.org/lab/base/randx"
	"cogentcore.org/lab/table"
	"cogentcore.org/lab/tensor"
)

//go:embed cu3d_obj_cat_props.csv
var content embed.FS

// CU3DCatPropsFile is the embedded file of category properties for the
// CU3D object set, for use with [Obj3D.OpenCatPropsFS] and [Content].
const CU3DCatPropsFile = "cu3d_obj_cat_props.csv"

// Content has the embedded data files: [CU3DCatPropsFile].
var Content = content

// Obj3D implements management of lists of 3D objects, organized in directories
// that provide the category names.
type Obj3D struct {

	// Path to object files: this should point to a directory that has
	// subdirectories that then have .obj files in them.
	Path string

	// NTestPerCat is the number of testing items per category.
	NTestPerCat int

	// Cats is the list of object categories (directory name).
	Cats []string

	// ObjFilesAll is the full list of objects, organized by category
	// (directory) and then filename.
	ObjFilesAll [][]string

	// ObjFilesTrain is the list of training objects, organized by
	// category (directory) and then filename.
	ObjFilesTrain [][]string

	// ObjFilesTest is the list of testing objects, organized by
	// category (directory) and then filename.
	ObjFilesTest [][]string

	// ObjCatProps has properties for each object category, used for rendering:
	// z_offset is extra offset to add to z-dimension (depth), for objects
	// that are larger than others in total size, despite normalizing along
	// individual axes.  y_rot_mirror is 1 (true) if the object has rough
	// mirror symmetry when rotated around the Y (vertical) axis 180 deg.
	ObjCatProps *table.Table

	// FlatAll is the flat list of all objects, as cat/filename.obj:
	// Flats() makes from above.
	FlatAll []string

	// FlatTrain is the flat list of all training objects, as
	// cat/filename.obj: Flats() makes from above.
	FlatTrain []string

	// FlatTest is the flat list of all testing objects, as
	// cat/filename.obj: Flats() makes from above.
	FlatTest []string

	// Rand is the random number generator used for the train / test split.
	// Uses the global generator if not set.
	Rand randx.Rand `display:"-"`
}

// OpenPath opens list of objs at given path
func (ob *Obj3D) OpenPath(path string) error {
	ob.Path = path
	return ob.Open()
}

// Open opens at Path
func (ob *Obj3D) Open() error {
	ob.Cats = fsx.Dirs(ob.Path)
	nc := len(ob.Cats)
	if nc == 0 {
		err := fmt.Errorf("Obj3D.Open() -- no directories for categories in: %s", ob.Path)
		log.Println(err)
		return err
	}
	ob.ObjFilesAll = make([][]string, nc)
	for ci := nc - 1; ci >= 0; ci-- {
		cat := ob.Cats[ci]
		cp := filepath.Join(ob.Path, cat)
		fls := fsx.Filenames(cp, ".obj")
		if len(fls) == 0 {
			ob.Cats = append(ob.Cats[:ci], ob.Cats[ci+1:]...)
			ob.ObjFilesAll = append(ob.ObjFilesAll[:ci], ob.ObjFilesAll[ci+1:]...)
			continue
		}
		ob.ObjFilesAll[ci] = fls
	}
	ob.Split()
	return nil
}

// Split does the train / test split
func (ob *Obj3D) Split() {
	if ob.Rand == nil {
		ob.Rand = randx.NewGlobalRand()
	}
	nc := len(ob.ObjFilesAll)
	ob.ObjFilesTrain = make([][]string, nc)
	ob.ObjFilesTest = make([][]string, nc)
	for ci, fls := range ob.ObjFilesAll {
		nitm := len(fls)
		ntst := ob.NTestPerCat
		if ntst >= nitm {
			ntst = nitm / 2
		}
		ntrn := nitm - ntst
		slist := ob.Rand.Perm(nitm)
		for i := 0; i < ntrn; i++ {
			ob.ObjFilesTrain[ci] = append(ob.ObjFilesTrain[ci], fls[slist[i]])
		}
		for i := ntrn; i < nitm; i++ {
			ob.ObjFilesTest[ci] = append(ob.ObjFilesTest[ci], fls[slist[i]])
		}
	}
	ob.Flats()
}

// OpenCatProps opens a table of category properties used in rendering
// typically expects z_offset and y_rot_mirror columns, but others can be added
// for ad-hoc uses beyond (or instead) of those.
func (ob *Obj3D) OpenCatProps(fname string) error {
	ob.ObjCatProps = table.New("ObjCatProps")
	return errors.Log(ob.ObjCatProps.OpenCSV(fsx.Filename(fname), tensor.Comma))
}

// OpenCatPropsFS opens a table of category properties from given filesystem,
// e.g., [Content] with [CU3DCatPropsFile].
func (ob *Obj3D) OpenCatPropsFS(fsys fs.FS, fname string) error {
	ob.ObjCatProps = table.New("ObjCatProps")
	return errors.Log(ob.ObjCatProps.OpenFS(fsys, fname, tensor.Comma))
}

// CatProp returns the value of given property column for given category,
// from [Obj3D.ObjCatProps]. Returns an error if not found.
func (ob *Obj3D) CatProp(cat, prop string) (float64, error) {
	if ob.ObjCatProps == nil {
		return 0, errors.New("obj3d: ObjCatProps not opened")
	}
	cc, err := ob.ObjCatProps.ColumnTry("category")
	if err != nil {
		return 0, err
	}
	pc, err := ob.ObjCatProps.ColumnTry(prop)
	if err != nil {
		return 0, err
	}
	for i := range ob.ObjCatProps.NumRows() {
		if cc.StringRow(i, 0) == cat {
			return pc.FloatRow(i, 0), nil
		}
	}
	return 0, fmt.Errorf("obj3d: category %q not found in ObjCatProps", cat)
}

// SelectCats filters the list of objs to those within given list of categories.
func (ob *Obj3D) SelectCats(cats []string) {
	nc := len(ob.Cats)
	for ci := nc - 1; ci >= 0; ci-- {
		cat := ob.Cats[ci]

		sel := false
		for _, cs := range cats {
			if cat == cs {
				sel = true
				break
			}
		}
		if !sel {
			ob.Cats = append(ob.Cats[:ci], ob.Cats[ci+1:]...)
			ob.ObjFilesAll = append(ob.ObjFilesAll[:ci], ob.ObjFilesAll[ci+1:]...)
			ob.ObjFilesTrain = append(ob.ObjFilesTrain[:ci], ob.ObjFilesTrain[ci+1:]...)
			ob.ObjFilesTest = append(ob.ObjFilesTest[:ci], ob.ObjFilesTest[ci+1:]...)
		}
	}
	ob.Flats()
}

// DeleteCats filters the list of objs to exclude those within given list of categories.
func (ob *Obj3D) DeleteCats(cats []string) {
	nc := len(ob.Cats)
	for ci := nc - 1; ci >= 0; ci-- {
		cat := ob.Cats[ci]

		del := false
		for _, cs := range cats {
			if cat == cs {
				del = true
				break
			}
		}
		if del {
			ob.Cats = append(ob.Cats[:ci], ob.Cats[ci+1:]...)
			ob.ObjFilesAll = append(ob.ObjFilesAll[:ci], ob.ObjFilesAll[ci+1:]...)
			ob.ObjFilesTrain = append(ob.ObjFilesTrain[:ci], ob.ObjFilesTrain[ci+1:]...)
			ob.ObjFilesTest = append(ob.ObjFilesTest[:ci], ob.ObjFilesTest[ci+1:]...)
		}
	}
	ob.Flats()
}

// SelectObjs filters the list of objs to those within given list of objects (contains)
func (ob *Obj3D) SelectObjs(objs []string) {
	for ci := range ob.ObjFilesAll {
		ob.ObjFilesAll[ci] = slices.DeleteFunc(ob.ObjFilesAll[ci], func(ofl string) bool {
			return !containsAny(ofl, objs)
		})
	}
	ob.Split()
}

// DeleteObjs filters the list of objs to exclude those within given list of objects (contains)
func (ob *Obj3D) DeleteObjs(objs []string) {
	for ci := range ob.ObjFilesAll {
		ob.ObjFilesAll[ci] = slices.DeleteFunc(ob.ObjFilesAll[ci], func(ofl string) bool {
			return containsAny(ofl, objs)
		})
	}
	ob.Split()
}

// containsAny returns true if s contains any of the given strings.
func containsAny(s string, strs []string) bool {
	for _, cs := range strs {
		if strings.Contains(s, cs) {
			return true
		}
	}
	return false
}

// Flats generates flat lists from categorized lists, in form categ/fname.obj
func (ob *Obj3D) Flats() {
	ob.FlatAll = ob.FlatImpl(ob.ObjFilesAll)
	ob.FlatTrain = ob.FlatImpl(ob.ObjFilesTrain)
	ob.FlatTest = ob.FlatImpl(ob.ObjFilesTest)
}

// FlatImpl generates flat lists from categorized lists, in form categ/fname.obj
func (ob *Obj3D) FlatImpl(objs [][]string) []string {
	var flat []string
	for ci, fls := range objs {
		cat := ob.Cats[ci]
		for _, fn := range fls {
			flat = append(flat, cat+"/"+fn)
		}
	}
	return flat
}
