package binsize

import (
	"debug/elf"
	"fmt"
	"os"
	"sort"
)

type SectionInfo struct {
	Name string `json:"name"`
	Size uint64 `json:"size"`
	Type string `json:"type"`
}

type SymbolInfo struct {
	Name string `json:"name"`
	Size uint64 `json:"size"`
}

type Report struct {
	Path       string        `json:"path"`
	FileBytes  int64         `json:"file_bytes"`
	Arch       string        `json:"arch"`
	Sections   []SectionInfo `json:"sections"`
	TopSymbols []SymbolInfo  `json:"top_symbols"`
}

func AnalyzeELF(path string, topN int) (*Report, error) {
	if topN <= 0 {
		topN = 15
	}
	st, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	// Follow symlinks but refuse FIFOs, devices and directories: opening a FIFO
	// with no writer would block forever.
	if !st.Mode().IsRegular() {
		return nil, fmt.Errorf("binsize: %s is not a regular file (%s)", path, st.Mode().Type())
	}
	f, err := elf.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open ELF %s: %w", path, err)
	}
	defer f.Close()

	rep := &Report{
		Path:      path,
		FileBytes: st.Size(),
		Arch:      f.Machine.String(),
	}

	for _, sec := range f.Sections {
		if sec.Size == 0 || sec.Name == "" {
			continue
		}
		rep.Sections = append(rep.Sections, SectionInfo{
			Name: sec.Name,
			Size: sec.Size,
			Type: sec.Type.String(),
		})
	}
	sort.Slice(rep.Sections, func(i, j int) bool { return rep.Sections[i].Size > rep.Sections[j].Size })

	syms, err := f.Symbols()
	if err == nil {
		for _, s := range syms {
			if s.Size == 0 || s.Name == "" {
				continue
			}
			rep.TopSymbols = append(rep.TopSymbols, SymbolInfo{Name: s.Name, Size: s.Size})
		}
		sort.Slice(rep.TopSymbols, func(i, j int) bool { return rep.TopSymbols[i].Size > rep.TopSymbols[j].Size })
		if len(rep.TopSymbols) > topN {
			rep.TopSymbols = rep.TopSymbols[:topN]
		}
	}
	return rep, nil
}
