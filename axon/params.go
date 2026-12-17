// Copyright (c) 2024, The Emergent Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package axon

import (
	"fmt"
	"reflect"
	"strings"

	"cogentcore.org/core/base/errors"
	"cogentcore.org/core/enums"
	"cogentcore.org/lab/base/mpi"
	"github.com/cogentcore/mvm/interp"
	"github.com/cogentcore/mvm/lang/golang"
	"github.com/emer/emergent/v2/params"
)

// type aliases for params generic types that we use:
type (
	// LayerSheets contains Layer parameter Sheets.
	LayerSheets = params.Sheets[*LayerParams]

	// LayerSheet is one Layer parameter Sheet.
	LayerSheet = params.Sheet[*LayerParams]

	// LayerSel is one Layer parameter Selector.
	LayerSel = params.Sel[*LayerParams]

	// LayerSearches is a list of parameter Search elements.
	LayerSearches = params.Searches[*LayerParams]

	// PathSheets contains Path parameter Sheets.
	PathSheets = params.Sheets[*PathParams]

	// PathSheet is one Path parameter Sheet.
	PathSheet = params.Sheet[*PathParams]

	// PathSel is one Path parameter Selector.
	PathSel = params.Sel[*PathParams]

	// PathSearches is a list of parameter Search elements.
	PathSearches = params.Searches[*PathParams]
)

// Params contains the [LayerParams] and [PathParams] parameter setting functions
// provided by the [emergent] [params] package.
type Params struct {

	// Layer has the parameters to apply to the [LayerParams] for layers.
	Layer LayerSheets `display:"-"`

	// Path has the parameters to apply to the [PathParams] for paths.
	Path PathSheets `display:"-"`

	// ExtraSheets has optional additional sheets of parameters to apply
	// after the default Base sheet. Use "Script" for default Script sheet.
	// Multiple names separated by spaces can be used (don't put spaces in Sheet names!)
	ExtraSheets string

	// Tag is an optional additional tag to add to log file names to identify
	// a specific run of the model (typically set by a config file or args).
	Tag string

	// Script is a parameter setting script, which adds to the Layer and Path sheets
	// typically using the "Script" set name.
	Script string `display:"-"`

	// Interp is the mvm interpreter for running the script.
	Interp *interp.Interp `display:"-"`
}

// ScriptParams is a template for mvm interpreted parameters
var ScriptParams = `sim.Sim.Params.Layer["Script"] = &axon.LayerSheet{
	&axon.LayerSel{Sel:"Layer", Set: func(ly *axon.LayerParams) {
		// set params
	}},
}
sim.Sim.Params.Path["Script"] = &axon.PathSheet{
	&axon.PathSel{Sel:"Path", Set: func(pt *axon.PathParams) {
		// set params
	}},
}
`

// Config configures the ExtraSheets, Tag, and Network fields, and
// initializes the mvm interpreter for dynamic parameter scripts.
// Pass a reflect.ValueOf(*Sim) to initialize the mvm interpreter:
// the script uses it as the variable sim.Sim.
// Sim must have Params in a field called Params.
func (pr *Params) Config(layer LayerSheets, path PathSheets, extraSheets, tag string, sim reflect.Value) {
	pr.Layer = layer
	pr.Path = path
	report := ""
	if extraSheets != "" {
		pr.ExtraSheets = extraSheets
		report += " ExtraSheets: " + extraSheets
	}
	if tag != "" {
		pr.Tag = tag
		report += " Tag: " + tag
	}
	if report != "" {
		mpi.Printf("Params Set: %s\n", report)
	}
	pr.Interp = interp.NewInterpreter(golang.GoSpec)
	axonEx := map[string]reflect.Value{
		"LayerParams": reflect.ValueOf((*LayerParams)(nil)),
		"PathParams":  reflect.ValueOf((*PathParams)(nil)),
		"LayerSel":    reflect.ValueOf((*LayerSel)(nil)),
		"LayerSheet":  reflect.ValueOf((*LayerSheet)(nil)),
		"LayerSheets": reflect.ValueOf((*LayerSheets)(nil)),
		"PathSel":     reflect.ValueOf((*PathSel)(nil)),
		"PathSheet":   reflect.ValueOf((*PathSheet)(nil)),
		"PathSheets":  reflect.ValueOf((*PathSheets)(nil)),
	}
	// enum values for parameters, for use in scripts, e.g.,
	// pt.Com.GType = axon.MaintG
	addEnumValues(axonEx, "", PathGTypesValues())
	addEnumValues(axonEx, "", PathTypesValues())
	addEnumValues(axonEx, "", LayerTypesValues())
	addEnumValues(axonEx, "", DAModTypesValues())
	addEnumValues(axonEx, "", ValenceTypesValues())
	addEnumValues(axonEx, "", GPLayerTypesValues())
	addEnumValues(axonEx, "ClampPlus", ClampPlusValues()) // names are trimmed
	pr.Interp.ImportPackageValues(map[string]map[string]reflect.Value{
		"github.com/emer/axon/axon": axonEx,
		// mvm binds a pointer as a variable of its element type.
		"github.com/emer/axon/sim/sim": {
			"Sim": sim,
		},
	})
	// The script uses the packages without importing them.
	pr.Interp.AutoImportPackages()
}

// addEnumValues adds the given enum values to the interpreter exports m,
// under their Go constant names: the prefix plus the value string
// (the prefix is for enums whose strings have it trimmed).
func addEnumValues[T enums.Enum](m map[string]reflect.Value, prefix string, vals []T) {
	for _, v := range vals {
		m[prefix+v.String()] = reflect.ValueOf(v)
	}
}

// Name returns name of current set of parameters, including Tag.
// if ExtraSheets is empty then it returns "Base", otherwise returns ExtraSheets
func (pr *Params) Name() string {
	rn := ""
	if pr.Tag != "" {
		rn += pr.Tag + "_"
	}
	if pr.ExtraSheets == "" {
		rn += "Base"
	} else {
		rn += pr.ExtraSheets
	}
	return rn
}

// RunName returns the name of a simulation run based on params Name()
// and starting run number.
func (pr *Params) RunName(startRun int) string {
	return fmt.Sprintf("%s_%03d", pr.Name(), startRun)
}

// ApplyAll applies all parameters to given network,
// using "Base" Sheet then any ExtraSheets,
// for Layer and Path params (each must have the named sheets,
// for proper error checking in case of typos).
func (pr *Params) ApplyAll(net *Network) {
	pr.ApplySheet(net, "Base")
	if pr.ExtraSheets == "" {
		return
	}
	if pr.Script != "" {
		_, err := pr.Interp.Eval("params", pr.Script)
		if err != nil {
			fmt.Println(pr.Script)
			errors.Log(err)
		}
	}
	sps := strings.Fields(pr.ExtraSheets)
	for _, ps := range sps {
		if ps == "Base" {
			continue
		}
		pr.ApplySheet(net, ps)
	}
}

// ApplySheet applies parameters for given [params.Sheet] name
// for Layer and Path params (each must have the named sheets,
// for proper error checking in case of typos).
func (pr *Params) ApplySheet(net *Network, sheetName string) error {
	lsheet, err := pr.Layer.SheetByName(sheetName)
	if err != nil {
		return err
	}
	psheet, err := pr.Path.SheetByName(sheetName)
	if err != nil {
		return err
	}
	lsheet.SelMatchReset()
	psheet.SelMatchReset()

	ApplyParamSheets(net, lsheet, psheet)
	lsheet.SelNoMatchWarn(sheetName, net.Name)
	psheet.SelNoMatchWarn(sheetName, net.Name)
	return nil
}

// ApplyParamSheets applies Layer and Path parameters from given sheets,
// returning true if any applied.
func ApplyParamSheets(net *Network, layer *params.Sheet[*LayerParams], path *params.Sheet[*PathParams]) bool {
	appl := ApplyLayerSheet(net, layer)
	appp := ApplyPathSheet(net, path)
	return appl || appp
}

// ApplyLayerSheet applies Layer parameters from given sheet,
// returning true if any applied.
func ApplyLayerSheet(net *Network, sheet *params.Sheet[*LayerParams]) bool {
	applied := false
	for _, ly := range net.Layers {
		app := sheet.Apply(ly.Params)
		ly.UpdateParams()
		if app {
			applied = true
		}
	}
	return applied
}

// ApplyPathSheet applies Path parameters from given sheet,
// returning true if any applied.
func ApplyPathSheet(net *Network, sheet *params.Sheet[*PathParams]) bool {
	applied := false
	for _, ly := range net.Layers {
		for _, pt := range ly.RecvPaths {
			app := sheet.Apply(pt.Params)
			pt.UpdateParams()
			if app {
				applied = true
			}
		}
	}
	return applied
}

// ApplyLayerSearch applies Layer [params.Searches] to network
// for parameter at given param index within that search,
// returning error for invalid index, and if no matching selections.
// Returns string descriptor for parameter to record in job.label.
func ApplyLayerSearch(net *Network, sr params.Searches[*LayerParams], paramIndex int) (string, error) {
	ps, val, lbl, err := sr.SearchValue(paramIndex)
	if err != nil {
		return lbl, err
	}
	applied := false
	for _, ly := range net.Layers {
		app := ps.Apply(ly.Params, val)
		ly.UpdateParams()
		if app {
			applied = true
		}
	}
	if !applied {
		return lbl, fmt.Errorf("No matches for Layer parameter search: %s", lbl)
	}
	return lbl, nil
}

// ApplyPathSearch applies Path [params.Searches] to network
// for parameter at given param index within that search,
// returning error for invalid index, and if no matching selections.
// Returns string descriptor for parameter to record in job.label.
func ApplyPathSearch(net *Network, sr params.Searches[*PathParams], paramIndex int) (string, error) {
	ps, val, lbl, err := sr.SearchValue(paramIndex)
	if err != nil {
		return lbl, err
	}
	applied := false
	for _, ly := range net.Layers {
		for _, pt := range ly.RecvPaths {
			app := ps.Apply(pt.Params, val)
			pt.UpdateParams()
			if app {
				applied = true
			}
		}
	}
	if !applied {
		return lbl, fmt.Errorf("No matches for Path parameter search: %s", lbl)
	}
	return lbl, nil
}
