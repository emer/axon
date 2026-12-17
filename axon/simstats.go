// Copyright (c) 2024, The Emergent Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package axon

import (
	"math"
	"reflect"
	"strings"
	"time"

	"cogentcore.org/core/base/errors"
	"cogentcore.org/core/base/metadata"
	"cogentcore.org/core/base/profile"
	"cogentcore.org/core/enums"
	"cogentcore.org/lab/matrix"
	"cogentcore.org/lab/plot"
	"cogentcore.org/lab/stats/metric"
	"cogentcore.org/lab/stats/stats"
	"cogentcore.org/lab/table"
	"cogentcore.org/lab/tensor"
	"cogentcore.org/lab/tensorfs"
	"github.com/emer/emergent/v2/looper"
)

const (
	// Start initializes stats, in start arg of StatFuncs call.
	Start = true

	// Step is an iteration update of stats, in start arg of StatFuncs call.
	Step = false
)

// StatsNode returns tensorfs Dir Node for given mode, level.
func StatsNode(statsDir *tensorfs.Node, mode, level enums.Enum) *tensorfs.Node {
	modeDir := statsDir.Dir(mode.String())
	return modeDir.Dir(level.String())
}

func StatsLayerValues(net *Network, curDir *tensorfs.Node, mode enums.Enum, di int, layName, varName string) *tensor.Float64 {
	curModeDir := curDir.Dir(mode.String())
	ly := net.LayerByName(layName)
	tsr := curModeDir.Float64(layName+"_"+varName, ly.Shape.Sizes...)
	ly.UnitValuesTensor(tsr, varName, di)
	return tsr
}

// LogFilename returns a standard log file name as netName_runName_logName.tsv
func LogFilename(netName, runName, logName string) string {
	return netName + "_" + runName + "_" + logName + ".tsv"
}

// OpenLogFile, if on == true, sets the log file for given table using given
// netName, runName, and logName in order.
func OpenLogFile(on bool, dt *table.Table, netName, runName, logName string) {
	if !on {
		return
	}
	fnm := LogFilename(netName, runName, logName)
	tensor.SetPrecision(dt, 4)
	dt.OpenLog(fnm, tensor.Tab)
}

// OpenLogFiles opens the log files for modes and levels of the looper,
// based on the lists of level names, ordered by modes in numerical order.
// The netName and runName are used for naming the file, along with
// the mode_level in lower case.
func OpenLogFiles(ls *looper.Stacks, statsDir *tensorfs.Node, netName, runName string, modeLevels [][]string) {
	modes := ls.Modes()
	for i, mode := range modes {
		if i >= len(modeLevels) {
			return
		}
		levels := modeLevels[i]
		st := ls.Stacks[mode]
		for _, level := range st.Order {
			on := false
			for _, lev := range levels {
				if lev == level.String() {
					on = true
					break
				}
			}
			if !on {
				continue
			}
			logName := strings.ToLower(mode.String() + "_" + level.String())
			dt := tensorfs.DirTable(StatsNode(statsDir, mode, level), nil)
			fnm := LogFilename(netName, runName, logName)
			tensor.SetPrecision(dt, 4)
			dt.OpenLog(fnm, tensor.Tab)
		}
	}
}

// CloseLogFiles closes all the log files for each mode and level of the looper,
// Excluding given level(s).
func CloseLogFiles(ls *looper.Stacks, statsDir *tensorfs.Node, exclude ...enums.Enum) {
	modes := ls.Modes() // mode enum order
	for _, mode := range modes {
		st := ls.Stacks[mode]
		for _, level := range st.Order {
			if StatExcludeLevel(level, exclude...) {
				continue
			}
			dt := tensorfs.DirTable(StatsNode(statsDir, mode, level), nil)
			dt.CloseLog()
		}
	}
}

// StatExcludeLevel returns true if given level is among the list of levels to exclude.
func StatExcludeLevel(level enums.Enum, exclude ...enums.Enum) bool {
	bail := false
	for _, ex := range exclude {
		if level == ex {
			bail = true
			break
		}
	}
	return bail
}

// StatLoopCounters adds the counters from each stack, loop level for given
// looper Stacks to the given tensorfs stats. This is typically the first
// Stat to add, so these counters will be used for X axis values.
// The stat is run with start = true before returning, so that the stats
// are already initialized first before anything else.
// The first mode's counters (typically Train) are automatically added to all
// subsequent modes so they automatically track training levels.
//   - currentDir is a tensorfs directory to store the current values of each counter.
//   - trialLevel is the Trial level enum, which automatically handles the
//     iteration over ndata parallel trials.
//   - exclude is a list of loop levels to exclude (e.g., Cycle).
func StatLoopCounters(statsDir, currentDir *tensorfs.Node, ls *looper.Stacks, net *Network, trialLevel enums.Enum, exclude ...enums.Enum) func(mode, level enums.Enum, start bool) {
	modes := ls.Modes() // mode enum order
	fun := func(mode, level enums.Enum, start bool) {
		for mi := range 2 {
			st := ls.Stacks[mode]
			prefix := ""
			if mi == 0 {
				if modes[mi].Int64() == mode.Int64() { // skip train in train..
					continue
				}
				ctrMode := modes[mi]
				st = ls.Stacks[ctrMode]
				prefix = ctrMode.String()
			}
			for _, lev := range st.Order {
				// don't record counter for levels above it
				if level.Int64() > lev.Int64() {
					continue
				}
				if StatExcludeLevel(lev, exclude...) {
					continue
				}
				name := prefix + lev.String() // name of stat = level
				ndata := int(net.Context().NData)
				modeDir := statsDir.Dir(mode.String())
				curModeDir := currentDir.Dir(mode.String())
				levelDir := modeDir.Dir(level.String())
				tsr := levelDir.Int(name)
				if start {
					tsr.SetNumRows(0)
					plot.SetFirstStyler(tsr, func(s *plot.Style) {
						s.Range.SetMin(0)
					})
					if level.Int64() == trialLevel.Int64() {
						for di := range ndata {
							curModeDir.Int(name, ndata).SetInt1D(0, di)
						}
					}
					metadata.SetDoc(tsr, "Loop counter for given level")
					continue
				}
				ctr := st.Loops[lev].Counter.Cur
				if level.Int64() == trialLevel.Int64() {
					for di := range ndata {
						curModeDir.Int(name, ndata).SetInt1D(ctr, di)
						tsr.AppendRowInt(ctr)
						if lev.Int64() == trialLevel.Int64() {
							ctr++
						}
					}
				} else {
					curModeDir.Int(name, 1).SetInt1D(ctr, 0)
					tsr.AppendRowInt(ctr)
				}
			}
		}
	}
	for _, md := range modes {
		st := ls.Stacks[md]
		for _, lev := range st.Order {
			if StatExcludeLevel(lev, exclude...) {
				continue
			}
			fun(md, lev, true)
		}
	}
	return fun
}

// StatRunName adds a "RunName" stat to every mode and level of looper,
// subject to exclusion list, which records the current value of the
// "RunName" string in ss.Current, which identifies the parameters and tag
// for this run.
func StatRunName(statsDir, currentDir *tensorfs.Node, ls *looper.Stacks, net *Network, trialLevel enums.Enum, exclude ...enums.Enum) func(mode, level enums.Enum, start bool) {
	return func(mode, level enums.Enum, start bool) {
		name := "RunName"
		modeDir := statsDir.Dir(mode.String())
		levelDir := modeDir.Dir(level.String())
		tsr := levelDir.StringValue(name)
		ndata := int(net.Context().NData)
		runNm := currentDir.StringValue(name, 1).String1D(0)

		if start {
			tsr.SetNumRows(0)
			metadata.SetDoc(tsr, "Identifies the current parameters and tag label for current runs, can be used to sort different runs during interactive exploration")
			return
		}
		if level.Int64() == trialLevel.Int64() {
			for range ndata {
				tsr.AppendRowString(runNm)
			}
		} else {
			tsr.AppendRowString(runNm)
		}
	}
}

// StatTrialName adds a "TrialName" stat to the given Trial level in every mode of looper,
// which records the current value of the "TrialName" string in ss.Current, which
// contains a string description of the current trial.
func StatTrialName(statsDir, currentDir *tensorfs.Node, ls *looper.Stacks, net *Network, trialLevel enums.Enum) func(mode, level enums.Enum, start bool) {
	return func(mode, level enums.Enum, start bool) {
		if level.Int64() != trialLevel.Int64() {
			return
		}
		name := "TrialName"
		modeDir := statsDir.Dir(mode.String())
		curModeDir := currentDir.Dir(mode.String())
		levelDir := modeDir.Dir(level.String())
		tsr := levelDir.StringValue(name)
		ndata := int(net.Context().NData)
		if start {
			tsr.SetNumRows(0)
			metadata.SetDoc(tsr, "Name of the current trial, generated by the environment to describe current input patterns")
			return
		}
		for di := range ndata {
			trlNm := curModeDir.StringValue(name, ndata).String1D(di)
			tsr.AppendRowString(trlNm)
		}
	}
}

// StatPerTrialMSec returns a Stats function that reports the number of milliseconds
// per trial, for the given levels and training mode enum values.
// Stats will be recorded a levels above the given trial level.
func StatPerTrialMSec(statsDir *tensorfs.Node, trainMode enums.Enum, trialLevel enums.Enum) func(mode, level enums.Enum, start bool) {
	var epcTimer profile.Time
	levels := make([]enums.Enum, 10) // should be enough
	levels[0] = trialLevel
	return func(mode, level enums.Enum, start bool) {
		levi := int(level.Int64() - trialLevel.Int64())
		if mode.Int64() != trainMode.Int64() || levi <= 0 {
			return
		}
		levels[levi] = level
		name := "PerTrialMSec"
		modeDir := statsDir.Dir(mode.String())
		levelDir := modeDir.Dir(level.String())
		tsr := levelDir.Float64(name)
		if start {
			tsr.SetNumRows(0)
			plot.SetFirstStyler(tsr, func(s *plot.Style) {
				s.Range.SetMin(0)
			})
			metadata.SetDoc(tsr, "Milliseconds per trial of wall-clock time, averaged over an epoch, to provide computational timing info")
			return
		}
		switch levi {
		case 1:
			epcTimer.Stop()
			subDir := modeDir.Dir(levels[0].String())
			trls := errors.Ignore1(subDir.Values())[0] // must be a stat
			epcTimer.N = trls.Len()
			pertrl := float64(epcTimer.Avg()) / float64(time.Millisecond)
			tsr.AppendRowFloat(pertrl)
			epcTimer.ResetStart()
		default:
			subDir := modeDir.Dir(levels[levi-1].String())
			tsr.AppendRow(stats.StatMean.Call(subDir.Value(name)))
		}
	}
}

// StatLayerActGe returns a Stats function that computes layer activity
// and Ge (excitatory conductdance; net input) stats, which are important targets
// of parameter tuning to ensure everything is in an appropriate dynamic range.
// It only runs for given trainMode at given trialLevel and above,
// with higher levels computing the Mean of lower levels.
func StatLayerActGe(statsDir *tensorfs.Node, net *Network, trainMode, trialLevel, runLevel enums.Enum, layerNames ...string) func(mode, level enums.Enum, start bool) {
	statNames := []string{"ActMAvg", "ActMMax", "MaxGeM"}
	statDocs := map[string]string{
		"ActMAvg": "Minus phase average activity in given layer. In general it is important for this to be somewhere around 0.1, depending on the type of layer. Adjust the Inhib.Gi parameter to control activity levels",
		"ActMMax": "Minus phase maximum activity in given layer. If a layer is not very active, then activity will not propagate efficiently to other layers, so this should be above .5 and ideally closer to .8 or .9. See MaxGeM to increase excitatory conductance if activity is too low, or Inhib.Gi can be reduced (see ActMAvg)",
		"MaxGeM":  "Minus phase maximum Ge excitatory conductance in given layer. In general this should be above 1, but not greater than 3 or so, but this can vary depending on layer type. If too low, then ActMMax can be too low. If too high, then neurons can be too binary, or numerical integration can even go awry. The per-path PathScale.Abs or sending layer Inhib.ActAvg.Nominal parameters can be adjusted to alter this value.",
	}
	levels := make([]enums.Enum, 10) // should be enough
	return func(mode, level enums.Enum, start bool) {
		levi := int(level.Int64() - trialLevel.Int64())
		if mode.Int64() != trainMode.Int64() || levi < 0 {
			return
		}
		levels[levi] = level
		modeDir := statsDir.Dir(mode.String())
		levelDir := modeDir.Dir(level.String())
		ndata := net.Context().NData
		for _, lnm := range layerNames {
			for si, statName := range statNames {
				ly := net.LayerByName(lnm)
				lpi := ly.Params.PoolIndex(0)
				name := lnm + "_" + statName
				tsr := levelDir.Float64(name)
				if start {
					tsr.SetNumRows(0)
					plot.SetFirstStyler(tsr, func(s *plot.Style) {
						s.Range.SetMin(0)
					})
					metadata.SetDoc(tsr, statDocs[statName])
					continue
				}
				switch levi {
				case 0:
					for di := range ndata {
						var stat float32
						switch si {
						case 0:
							stat = PoolAvgMax(AMAct, AMMinus, Avg, lpi, di)
						case 1:
							stat = PoolAvgMax(AMAct, AMMinus, Max, lpi, di)
						case 2:
							stat = PoolAvgMax(AMGeInt, AMMinus, Max, lpi, di)
						}
						tsr.AppendRowFloat(float64(stat))
					}
				case int(runLevel.Int64() - trialLevel.Int64()):
					subDir := modeDir.Dir(levels[levi-1].String())
					tsr.AppendRow(stats.StatFinal.Call(subDir.Value(name)))
				default:
					subDir := modeDir.Dir(levels[levi-1].String())
					if levi == 1 && si == 0 { // use official longer timescale avg stat here
						tsr.AppendRowFloat(float64(LayerStates.Value(int(ly.Index), 0, int(LayerActMAvg))))
					} else {
						tsr.AppendRow(stats.StatMean.Call(subDir.Value(name)))
					}
				}
			}
		}
	}
}

// StatLayerGiMult returns a Stats function that records [LayerGiMult] stats,
// for given layer names. This should be computed at the epoch level or above
// (not the trial level, because this value is not per-ndata and will not sync
// with other trial level stats).
func StatLayerGiMult(statsDir *tensorfs.Node, net *Network, trainMode, epochLevel, runLevel enums.Enum, layerNames ...string) func(mode, level enums.Enum, start bool) {
	statNames := []string{"GiMult"}
	statDocs := map[string]string{
		"GiMult": "Adaptive multiplier on layer-level inhibitory conductance, when this is subject to adaptation via Inhib.ActAvg.AdaptGi parameters. Starts out at 1 and moves up or down to maintain target range of activity level (see ActMAvg stat for activity level).",
	}
	levels := make([]enums.Enum, 10) // should be enough
	return func(mode, level enums.Enum, start bool) {
		levi := int(level.Int64() - epochLevel.Int64())
		if mode.Int64() != trainMode.Int64() || levi < 0 {
			return
		}
		levels[levi] = level
		modeDir := statsDir.Dir(mode.String())
		levelDir := modeDir.Dir(level.String())
		for _, lnm := range layerNames {
			for si, statName := range statNames {
				ly := net.LayerByName(lnm)
				li := ly.Params.Index
				name := lnm + "_" + statName
				tsr := levelDir.Float64(name)
				if start {
					tsr.SetNumRows(0)
					plot.SetFirstStyler(tsr, func(s *plot.Style) {
						s.Range.SetMin(0)
					})
					metadata.SetDoc(tsr, statDocs[statName])
					continue
				}
				switch levi {
				case 0:
					var stat float32
					switch si {
					case 0:
						stat = LayerStates.Value(int(li), int(0), int(LayerGiMult))
					}
					tsr.AppendRowFloat(float64(stat))
				case int(runLevel.Int64() - epochLevel.Int64()):
					subDir := modeDir.Dir(levels[levi-1].String())
					tsr.AppendRow(stats.StatFinal.Call(subDir.Value(name)))
				default:
					subDir := modeDir.Dir(levels[levi-1].String())
					tsr.AppendRow(stats.StatMean.Call(subDir.Value(name)))
				}
			}
		}
	}
}

// StatLayerState returns a Stats function that records layer state
// It runs for given mode and level, recording given variable
// for given layer names. if isTrialLevel is true, the level is a
// trial level that needs iterating over NData.
func StatLayerState(statsDir *tensorfs.Node, net *Network, smode, slevel enums.Enum, isTrialLevel bool, variable string, layerNames ...string) func(mode, level enums.Enum, start bool) {
	return func(mode, level enums.Enum, start bool) {
		if mode.Int64() != smode.Int64() || level.Int64() != slevel.Int64() {
			return
		}
		modeDir := statsDir.Dir(mode.String())
		levelDir := modeDir.Dir(level.String())
		ndata := int(net.Context().NData)
		if !isTrialLevel {
			ndata = 1
		}
		for _, lnm := range layerNames {
			ly := net.LayerByName(lnm)
			name := lnm + "_" + variable
			sizes := []int{ndata}
			sizes = append(sizes, ly.GetSampleShape().Sizes...)
			tsr := levelDir.Float64(name, sizes...)
			if start {
				tsr.SetNumRows(0)
				metadata.SetDoc(tsr, "Recording of given layer's state for given variable. This is a tensor quantity so plots only show the first value by default.")
				continue
			}
			for di := range ndata {
				row := tsr.DimSize(0)
				tsr.SetNumRows(row + 1)
				rtsr := tsr.RowTensor(row)
				ly.UnitValuesSampleTensor(rtsr, variable, di)
			}
		}
	}
}

// PCAStrongThr is the threshold for counting PCA eigenvalues as "strong".
var PCAStrongThr = 0.01

// StatPCA returns a Stats function that computes PCA NStrong, Top5, Next5, and Rest
// stats, which are important for tracking hogging dynamics where the representational
// space is not efficiently distributed. Uses Sample units for layers, and SVD computation
// is reasonably efficient.
// It only runs for given trainMode, from given Trial level upward,
// with higher levels computing the Mean of lower levels.
// Trial level just records ActM values for layers in a separate PCA subdir,
// which are input to next level computation where PCA is computed.
func StatPCA(statsDir, currentDir *tensorfs.Node, net *Network, interval int, trainMode, trialLevel, runLevel enums.Enum, layerNames ...string) func(mode, level enums.Enum, start bool, epc int) {
	statNames := []string{"PCA_NStrong", "PCA_Top5", "PCA_Next", "PCA_Rest"}
	statDocs := map[string]string{
		"PCA_NStrong": "The number of PCA components in the covariance matrix of layer activity across the epoch, which have an eigenvalue above the PCAStrongThr (0.01 default), indicating that a component is making at least some kind of reasonable contribution to the overall representational space. In general this indicates how much `information' present in the layer's representations, with higher values generally being better.",
		"PCA_Top5":    "The summed strength of the eigenvalues for the top 5 PCA components in the covariance matrix of layer activity across the epoch. If these are very strong, it can indicate that the layer's activity is insufficiently diverse, and is being dominated by a few strong representations (i.e., `hog' units). See PCA_Next and PCA_Rest for comparisons; These values are only meaningful in evaluating the effects of different parameters that alter the balance of these factors: absolute values are not well defined.",
		"PCA_Next":    "The summed strength of the next 5 eigenvalues (see PCA_Top5). The relative strengths of this compared with Top5 gives a better sense of the balance vs. `hog' unit dynamic.",
		"PCA_Rest":    "The summed strength of the remaining eigenvalues beyond the top 10, which is useful in the same way PCA_Next is relative to PCA_Top5.",
	}
	levels := make([]enums.Enum, 10) // should be enough
	return func(mode, level enums.Enum, start bool, epc int) {
		levi := int(level.Int64() - trialLevel.Int64())
		if mode.Int64() != trainMode.Int64() || levi < 0 {
			return
		}
		levels[levi] = level
		modeDir := statsDir.Dir(mode.String())
		curModeDir := currentDir.Dir(mode.String())
		curPCADir := curModeDir.Dir("PCA")
		pcaDir := statsDir.Dir("PCA")
		levelDir := modeDir.Dir(level.String())
		ndata := int(net.Context().NData)
		for _, lnm := range layerNames {
			ly := net.LayerByName(lnm)
			sizes := []int{ndata}
			sizes = append(sizes, ly.GetSampleShape().Sizes...)
			vtsr := pcaDir.Float64(lnm, sizes...)
			if levi == 0 {
				ltsr := curPCADir.Float64(lnm+"_ActM", ly.GetSampleShape().Sizes...)
				if start {
					vtsr.SetNumRows(0)
				} else {
					for di := range ndata {
						ly.UnitValuesSampleTensor(ltsr, "ActM", di)
						vtsr.AppendRow(ltsr)
					}
				}
				continue
			}
			var svals [4]float64 // in statNames order
			hasNew := false
			if !start && levi == 1 {
				if interval > 0 && epc%interval == 0 {
					hasNew = true
					vals := curPCADir.Float64("Vals_" + lnm)
					covar := curPCADir.Float64("Covar_" + lnm)
					metric.CovarianceMatrixOut(metric.Covariance, vtsr, covar)
					matrix.SVDValuesOut(covar, vals)
					ln := vals.Len()
					for i := range ln {
						v := vals.Float1D(i)
						if v < PCAStrongThr {
							svals[0] = float64(i)
							break
						}
					}
					for i := range 5 {
						if ln >= 5 {
							svals[1] += vals.Float1D(i)
						}
						if ln >= 10 {
							svals[2] += vals.Float1D(i + 5)
						}
					}
					svals[1] /= 5
					svals[2] /= 5
					if ln > 10 {
						sum := stats.Sum(vals).Float1D(0)
						svals[3] = (sum - (svals[1] + svals[2])) / float64(ln-10)
					}
				}
			}
			for si, statName := range statNames {
				name := lnm + "_" + statName
				tsr := levelDir.Float64(name)
				if start {
					tsr.SetNumRows(0)
					plot.SetFirstStyler(tsr, func(s *plot.Style) {
						s.Range.SetMin(0)
					})
					metadata.SetDoc(tsr, statDocs[statName])
					continue
				}
				switch levi {
				case 1:
					var stat float64
					nr := tsr.DimSize(0)
					if nr > 0 {
						stat = tsr.FloatRow(nr-1, 0)
					}
					if hasNew {
						stat = svals[si]
					}
					tsr.AppendRowFloat(float64(stat))
				case int(runLevel.Int64() - trialLevel.Int64()):
					subDir := modeDir.Dir(levels[levi-1].String())
					tsr.AppendRow(stats.StatFinal.Call(subDir.Value(name)))
				default:
					subDir := modeDir.Dir(levels[levi-1].String())
					tsr.AppendRow(stats.StatMean.Call(subDir.Value(name)))
				}
			}
		}
	}
}

// StatCorSim returns a Stats function that records 1 - [LayerPhaseDiff] stats,
// i.e., Correlation-based similarity, for given layer names.
func StatCorSim(statsDir, currentDir *tensorfs.Node, net *Network, trialLevel, runLevel enums.Enum, layerNames ...string) func(mode, level enums.Enum, start bool) {
	levels := make([]enums.Enum, 10) // should be enough
	levels[0] = trialLevel
	return func(mode, level enums.Enum, start bool) {
		levi := int(level.Int64() - trialLevel.Int64())
		if levi < 0 {
			return
		}
		levels[levi] = level
		modeDir := statsDir.Dir(mode.String())
		curModeDir := currentDir.Dir(mode.String())
		levelDir := modeDir.Dir(level.String())
		ndata := int(net.Context().NData)
		for _, lnm := range layerNames {
			ly := net.LayerByName(lnm)
			li := ly.Params.Index
			name := lnm + "_CorSim"
			tsr := levelDir.Float64(name)
			if start {
				tsr.SetNumRows(0)
				plot.SetFirstStyler(tsr, func(s *plot.Style) {
					s.Range.SetMin(0).SetMax(1)
					s.On = true
				})
				metadata.SetDoc(tsr, "The correlation-based similarity of the neural activity patterns between the minus and plus phase (1 = patterns are effectively identical). For target layers, this is good continuous, normalized measure of learning performance, which can be more sensitive than thresholded SSE measures. For hidden layers, it indicates the magnitude of the temporal derivative error signal, which will generally be larger for layers close to targets.")
				continue
			}
			switch levi {
			case 0: // trial
				for di := range ndata {
					stat := 1.0 - float64(LayerStates.Value(int(li), int(di), int(LayerPhaseDiff)))
					curModeDir.Float64(name, ndata).SetFloat1D(stat, di)
					tsr.AppendRowFloat(float64(stat))
				}
			case int(runLevel.Int64() - trialLevel.Int64()):
				subDir := modeDir.Dir(levels[levi-1].String())
				tsr.AppendRow(stats.StatFinal.Call(subDir.Value(name)))
			default:
				subDir := modeDir.Dir(levels[levi-1].String())
				tsr.AppendRow(stats.StatMean.Call(subDir.Value(name)))
			}
		}
	}
}

// StatPrevCorSim returns a Stats function that compute correlations
// between previous trial activity state and current minus phase and
// plus phase state. This is important for predictive learning.
func StatPrevCorSim(statsDir, currentDir *tensorfs.Node, net *Network, trialLevel, runLevel enums.Enum, layerNames ...string) func(mode, level enums.Enum, start bool) {
	statNames := []string{"PrevToM", "PrevToP"}
	statDocs := map[string]string{
		"PrevToM": "The correlation-based similarity of the neural activity patterns between the previous trial's final state, and the current trial's minus phase (1  = activity patterns are effectively identical). In predictive learning, this indicates the extent to which the layer is just predicting that the same thing will persist, which can indicate a failure to learn actual time-varying predictions. Compare this value against CorSim as a kind of baseline, and against PrevToP as another baseline indicating the actual level of per-trial variation over time.",
		"PrevToP": "The correlation-based similarity of the neural activity patterns between the previous trial's final state, and the current trial's plus phase (1  = activity patterns are effectively identical). This indicates the extent of actual change over time in an input or target layer, as a point of reference for interpreting PrevToM and CorSim stats.",
	}
	levels := make([]enums.Enum, 10) // should be enough
	levels[0] = trialLevel
	return func(mode, level enums.Enum, start bool) {
		levi := int(level.Int64() - trialLevel.Int64())
		if levi < 0 {
			return
		}
		levels[levi] = level
		modeDir := statsDir.Dir(mode.String())
		curModeDir := currentDir.Dir(mode.String())
		levelDir := modeDir.Dir(level.String())
		ndata := int(net.Context().NData)
		for _, lnm := range layerNames {
			for si, statName := range statNames {
				ly := net.LayerByName(lnm)
				name := lnm + "_" + statName
				tsr := levelDir.Float64(name)
				if start {
					tsr.SetNumRows(0)
					plot.SetFirstStyler(tsr, func(s *plot.Style) {
						s.Range.SetMin(0).SetMax(1)
					})
					metadata.SetDoc(tsr, statDocs[statName])
					continue
				}
				switch levi {
				case 0:
					// note: current lnm + _var is standard reusable unit vals buffer
					actM := curModeDir.Float64(lnm+"_ActM", ly.GetSampleShape().Sizes...)
					actP := curModeDir.Float64(lnm+"_ActP", ly.GetSampleShape().Sizes...)
					// note: CaD is sufficiently stable that it is fine to compare with ActM and ActP
					prev := curModeDir.Float64(lnm+"_CaDPrev", ly.GetSampleShape().Sizes...)
					for di := range ndata {
						ly.UnitValuesSampleTensor(prev, "CaDPrev", di)
						prev.SetShapeSizes(prev.Len()) // set to 1D -- inexpensive and faster for computation
						var stat float64
						switch si {
						case 0:
							ly.UnitValuesSampleTensor(actM, "ActM", di)
							actM.SetShapeSizes(actM.Len())
							stat = metric.Correlation(actM, prev).Float1D(0)
						case 1:
							ly.UnitValuesSampleTensor(actP, "ActP", di)
							actP.SetShapeSizes(actP.Len())
							stat = metric.Correlation(actP, prev).Float1D(0)
						}
						curModeDir.Float64(name, ndata).SetFloat1D(stat, di)
						tsr.AppendRowFloat(stat)
					}
				case int(runLevel.Int64() - trialLevel.Int64()):
					subDir := modeDir.Dir(levels[levi-1].String())
					tsr.AppendRow(stats.StatFinal.Call(subDir.Value(name)))
				default:
					subDir := modeDir.Dir(levels[levi-1].String())
					tsr.AppendRow(stats.StatMean.Call(subDir.Value(name)))
				}
			}
		}
	}
}

// StatLevelAll returns a Stats function that copies stats from given mode
// and level, without resetting at the start, to accumulate all rows
// over time until reset manually. The styleFunc, if non-nil, does plot styling
// based on the current column.
func StatLevelAll(statsDir *tensorfs.Node, srcMode, srcLevel enums.Enum, styleFunc func(s *plot.Style, col tensor.Values)) func(mode, level enums.Enum, start bool) {
	return func(mode, level enums.Enum, start bool) {
		if srcMode.Int64() != mode.Int64() || srcLevel.Int64() != level.Int64() {
			return
		}
		modeDir := statsDir.Dir(mode.String())
		levelDir := modeDir.Dir(level.String())
		allDir := modeDir.Dir(level.String() + "All")
		cols := levelDir.NodesFunc(nil) // all nodes
		for _, cl := range cols {
			clv := cl.Tensor.(tensor.Values)
			if clv.NumDims() == 0 || clv.DimSize(0) == 0 {
				continue
			}
			if start {
				trg := tensorfs.ValueType(allDir, cl.Name(), clv.DataType(), clv.ShapeSizes()...)
				if trg.Len() == 0 {
					if styleFunc != nil {
						plot.SetFirstStyler(trg, func(s *plot.Style) {
							styleFunc(s, clv)
						})
					}
					trg.SetNumRows(0)
				}
			} else {
				trg := tensorfs.ValueType(allDir, cl.Name(), clv.DataType())
				trg.AppendRow(clv.RowTensor(clv.DimSize(0) - 1))
			}
		}
	}
}

// StatCopyLevel returns a Stats function that copies given stat names from given
// source mode and level, into given target mode at the same level.
// The styleFunc, if non-nil, does plot styling based on the current column name.
// Due to asymmetries in timing for when stats are made, this assumes a Float64
// scalar stat value. runLevel is used for getting a final value, else an average.
func StatCopyLevel(statsDir *tensorfs.Node, trgMode, srcMode, srcLevel, runLevel enums.Enum, styleFunc func(s *plot.Style, stName string), statNames ...string) func(mode, level enums.Enum, start bool) {
	levels := make([]enums.Enum, 10) // should be enough
	return func(mode, level enums.Enum, start bool) {
		levi := int(level.Int64() - srcLevel.Int64())
		if trgMode.Int64() != mode.Int64() || levi < 0 {
			return
		}
		levels[levi] = level
		modeDir := statsDir.Dir(mode.String())
		levelDir := modeDir.Dir(level.String())

		srcModeDir := statsDir.Dir(srcMode.String())
		srcLevelDir := srcModeDir.Dir(srcLevel.String())
		for _, snm := range statNames {
			name := srcMode.String() + "_" + snm
			tsr := levelDir.Float64(name)
			if start {
				if tsr.Len() == 0 {
					if styleFunc != nil {
						plot.SetFirstStyler(tsr, func(s *plot.Style) {
							styleFunc(s, snm)
						})
					}
				}
				tsr.SetNumRows(0)
				continue
			}
			switch levi {
			case 0:
				cl := srcLevelDir.Node(snm)
				if cl == nil || cl.Tensor == nil {
					continue
				}
				clv := cl.Tensor.(tensor.Values)
				if clv.NumDims() == 0 || clv.DimSize(0) == 0 {
					continue
				}
				tsr := levelDir.Float64(name)
				tsr.AppendRow(clv.RowTensor(clv.DimSize(0) - 1))
			case int(runLevel.Int64() - srcLevel.Int64()):
				subDir := modeDir.Dir(levels[levi-1].String())
				tsr.AppendRow(stats.StatFinal.Call(subDir.Value(name)))
			default:
				subDir := modeDir.Dir(levels[levi-1].String())
				tsr.AppendRow(stats.StatMean.Call(subDir.Value(name)))
			}
		}
	}
}

// StatLearnTiming returns a Stats function that records the learning timing
// parameters, including the MinusCycle (and StdDev) and LearnNow values
// in the given layers.
func StatLearnTiming(statsDir, currentDir *tensorfs.Node, net *Network, trialLevel, runLevel enums.Enum, layerNames ...string) func(mode, level enums.Enum, start bool) {
	statNames := []string{"MinusCycMean", "MinusCycStDev", "MinusCycErrs", "MinusWindow", "EnabledCyc", "LearnNow"}
	statDocs := map[string]string{
		"MinusCycMean":   "Mean MinusCycle, only for CaD above threshold, relative to the theta cycle (trial)",
		"MinusCycStdDev": "Standard deviation of MinusCycle.",
		"MinusCycErrs":   "MinusCycle values out of standard minus phase range.",
		"MinusWindow":    "Mean Minus Window cycle, relative to the theta cycle (trial)",
		"EnabledCyc":     "Mean Enabled cycle, relative to the theta cycle (trial)",
		"LearnNow":       "Mean LearnNow cycle, relative to the theta cycle (trial)",
	}
	levels := make([]enums.Enum, 10) // should be enough
	levels[0] = trialLevel
	return func(mode, level enums.Enum, start bool) {
		levi := int(level.Int64() - trialLevel.Int64())
		if levi < 0 {
			return
		}
		levels[levi] = level
		modeDir := statsDir.Dir(mode.String())
		curModeDir := currentDir.Dir(mode.String())
		levelDir := modeDir.Dir(level.String())
		ndata := int(net.Context().NData)
		ctx := net.Context()
		isiCyc := ctx.ISICycles
		plusCyc := float64(ctx.PlusCycles)
		errThr := float64(isiCyc + ctx.MinusCycles/2)
		nan := math.NaN()
		for _, lnm := range layerNames {
			for si, statName := range statNames {
				ly := net.LayerByName(lnm)
				name := lnm + "_" + statName
				tsr := levelDir.Float64(name)
				if start {
					tsr.SetNumRows(0)
					// plot.SetFirstStyler(tsr, func(s *plot.Style) {
					// 	s.Range.SetMin(0).SetMax(1)
					// })
					metadata.SetDoc(tsr, statDocs[statName])
					continue
				}
				switch levi {
				case 0:
					if si == 2 {
						continue
					}
					// note: current lnm + _var is standard reusable unit vals buffer
					anow := curModeDir.Float64(lnm+"_LearnNow", ly.GetSampleShape().Sizes...)
					cads := curModeDir.Float64(lnm+"_CaD", ly.GetSampleShape().Sizes...)
					for di := range ndata {
						ly.UnitValuesSampleTensor(cads, "CaD", di)
						n := cads.Len()
						cads.SetShapeSizes(n)
						switch si {
						case 0, 1:
							ly.UnitValuesSampleTensor(anow, "MinusCycle", di)
						case 3:
							ly.UnitValuesSampleTensor(anow, "MinusWindow", di)
						case 4:
							ly.UnitValuesSampleTensor(anow, "Enabled", di)
						case 5:
							ly.UnitValuesSampleTensor(anow, "LearnNow", di)
						}
						anow.SetShapeSizes(n) // set to 1D -- faster
						msErr := 0
						for i := range n {
							// note: cycle values are already normalized to start at current thetacycle
							// and are set to NaN if 0
							ov := anow.Float1D(i)
							cad := float32(cads.Float1D(i))
							if math.IsNaN(ov) || cad < ly.Params.Learn.Timing.LearnThr {
								anow.SetFloat1D(nan, i)
								continue
							}
							fv := ov
							if si == 0 {
								if ov < 0 {
									fv = nan
									msErr++
								} else if ov > errThr {
									msErr++
								}
							} else if ov < -plusCyc {
								fv = nan // only record enabled neurons that got above threshold!
							}
							anow.SetFloat1D(fv, i)
						}
						var stat float64
						switch si {
						case 1:
							stat = stats.Std(anow).Float1D(0)
						default:
							stat = stats.Mean(anow).Float1D(0)
							if stat == 0 {
								stat = nan
							}
						}
						curModeDir.Float64(name, ndata).SetFloat1D(stat, di)
						tsr.AppendRowFloat(stat)
						if si == 0 {
							snm := lnm + "_MinusCycErrs"
							tsr := levelDir.Float64(snm)
							tsr.AppendRowFloat(float64(msErr))
						}
					}
				case int(runLevel.Int64() - trialLevel.Int64()):
					subDir := modeDir.Dir(levels[levi-1].String())
					tsr.AppendRow(stats.StatFinal.Call(subDir.Value(name)))
				default:
					subDir := modeDir.Dir(levels[levi-1].String())
					tsr.AppendRow(stats.StatMean.Call(subDir.Value(name)))
				}
			}
		}
	}
}

// FieldValue holds the value of a field in a struct.
type FieldValue struct {
	Path          string
	Field         reflect.StructField
	Value, Parent reflect.Value
}

// StructValues returns a list of [FieldValue]s for fields of given struct,
// including any sub-fields, subject to filtering from the given should function
// which returns true for anything to include and false to exclude.
// You must pass a pointer to the object, so that the values are addressable.
func StructValues(obj any, should func(parent reflect.Value, field reflect.StructField, value reflect.Value) bool) []*FieldValue {
	var vals []*FieldValue
	val := reflect.ValueOf(obj).Elem()
	parName := ""
	WalkFields(val, should,
		func(parent reflect.Value, field reflect.StructField, value reflect.Value) {
			fkind := field.Type.Kind()
			fname := field.Name
			if val.Addr().Interface() == parent.Addr().Interface() { // top-level
				if fkind == reflect.Struct {
					parName = fname
					return
				}
			} else {
				fname = parName + "." + fname
			}
			sv := &FieldValue{Path: fname, Field: field, Value: value, Parent: parent}
			vals = append(vals, sv)
		})
	return vals
}

func WalkFields(parent reflect.Value, should func(parent reflect.Value, field reflect.StructField, value reflect.Value) bool, walk func(parent reflect.Value, field reflect.StructField, value reflect.Value)) {
	typ := parent.Type()
	for i := 0; i < typ.NumField(); i++ {
		field := typ.Field(i)
		if !field.IsExported() {
			continue
		}
		value := parent.Field(i)
		if !should(parent, field, value) {
			continue
		}
		if field.Type.Kind() == reflect.Struct {
			walk(parent, field, value)
			WalkFields(value, should, walk)
		} else {
			walk(parent, field, value)
		}
	}
}
