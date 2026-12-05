#!/usr/bin/env perl
# 日本語LaTeX (LuaLaTeX + jlreq) 用の latexmk 設定
$pdf_mode         = 4;   # lualatex で PDF を直接生成
$lualatex         = 'lualatex -synctex=1 -halt-on-error -interaction=nonstopmode %O %S';
$bibtex           = 'upbibtex %O %B';
$makeindex        = 'upmendex %O -o %D %S';
$out_dir          = 'build';
