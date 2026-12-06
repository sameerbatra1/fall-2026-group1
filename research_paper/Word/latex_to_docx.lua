-- Make the pandoc Word export follow the LaTeX layout:
--   \paragraph headings (level 4) become bold run-in labels, not numbered headings;
--   appendix sections (ids starting "app:") are lettered A, B, C, and references to them follow.

local letters = {}

local function collect(doc)
  local n = 0
  for _, b in ipairs(doc.blocks) do
    if b.t == "Header" and b.level == 1 and b.identifier:match("^app:") then
      n = n + 1
      letters[b.identifier] = string.char(64 + n)
    end
  end
end

local function fix_blocks(blocks)
  local out = {}
  local i = 1
  while i <= #blocks do
    local b = blocks[i]
    if b.t == "Header" and b.level >= 4 then
      local label = pandoc.Strong(b.content)
      local nxt = blocks[i + 1]
      if nxt and nxt.t == "Para" then
        local inl = pandoc.List({label, pandoc.Space()})
        inl:extend(nxt.content)
        table.insert(out, pandoc.Para(inl))
        i = i + 2
      else
        table.insert(out, pandoc.Para({label}))
        i = i + 1
      end
    else
      if b.t == "Header" and letters[b.identifier] then
        b.classes:insert("unnumbered")
        local c = pandoc.List({pandoc.Str("Appendix " .. letters[b.identifier] .. "."), pandoc.Space()})
        c:extend(b.content)
        b.content = c
      end
      table.insert(out, b)
      i = i + 1
    end
  end
  return out
end

function Pandoc(doc)
  collect(doc)
  doc.blocks = fix_blocks(doc.blocks)
  doc = doc:walk({
    Link = function(l)
      local id = l.target:match("^#(app:.*)$")
      if id and letters[id] then
        l.content = {pandoc.Str(letters[id])}
      end
      return l
    end
  })
  return doc
end
