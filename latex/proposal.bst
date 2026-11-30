% Number references in citation order and print only authors, title, venue, and year.
ENTRY
  { author
    title
    journal
    booktitle
    archiveprefix
    year
  }
  {}
  {}

INTEGERS { name.index name.count entry.count }
STRINGS { name.list current.name author.text venue.text }

FUNCTION {field.or.null}
{ duplicate$ empty$
    { pop$ "" }
    'skip$
  if$
}

FUNCTION {format.authors}
{ author empty$
    { "" }
    { author 'name.list :=
      name.list num.names$ 'name.count :=
      #1 'name.index :=
      "" 'author.text :=
      { name.index #4 <
          { name.index name.count > { #0 } { #1 } if$ }
          { #0 }
        if$
      }
      { name.list name.index "{ff~}{vv~}{ll}{, jj}" format.name$ 'current.name :=
        current.name "others" =
          { author.text " et~al." * 'author.text :=
            #4 'name.index :=
            #0 'name.count :=
          }
          { name.index #1 >
              { author.text ", " * current.name * 'author.text := }
              { current.name 'author.text := }
            if$
            name.index #1 + 'name.index :=
          }
        if$
      }
      while$
      name.count #3 >
        { author.text " et~al." * }
        { author.text }
      if$
    }
  if$
}

FUNCTION {format.venue}
{ journal empty$
    { booktitle empty$
        { archiveprefix field.or.null }
        { booktitle }
      if$
    }
    { journal #1 #5 substring$ "l" change.case$ "arxiv" =
        { "arXiv" }
        { journal }
      if$
    }
  if$
}

FUNCTION {write.sentence}
{ duplicate$ empty$
    { pop$ }
    { add.period$ write$ newline$ }
  if$
}

FUNCTION {write.entry}
{ "\bibitem{" write$
  cite$ write$
  "}" write$ newline$
  format.authors write.sentence
  title field.or.null write.sentence
  format.venue 'venue.text :=
  venue.text empty$
    { year field.or.null }
    { year empty$
        { venue.text }
        { venue.text ", " * year * }
      if$
    }
  if$
  write.sentence
  newline$
}

FUNCTION {article} { write.entry }
FUNCTION {book} { write.entry }
FUNCTION {incollection} { write.entry }
FUNCTION {inproceedings} { write.entry }
FUNCTION {misc} { write.entry }
FUNCTION {default.type} { write.entry }

FUNCTION {count.entry}
{ entry.count #1 + 'entry.count := }

FUNCTION {initialize.count}
{ #0 'entry.count := }

FUNCTION {begin.bibliography}
{ preamble$ empty$
    'skip$
    { preamble$ write$ newline$ }
  if$
  "\begin{thebibliography}{" write$
  entry.count int.to.str$ write$
  "}" write$ newline$ newline$
}

FUNCTION {end.bibliography}
{ "\end{thebibliography}" write$ newline$ }

READ

EXECUTE {initialize.count}
ITERATE {count.entry}
EXECUTE {begin.bibliography}
ITERATE {call.type$}
EXECUTE {end.bibliography}
