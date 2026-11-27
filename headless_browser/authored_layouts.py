"""HTML layouts authored in this Codex session for the controlled dataset."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Layout:
    name: str
    frame: str
    rows: tuple[str, ...]

    def render(self, paragraphs):
        return self.frame.format(rows="\n".join(
            self.rows[index % len(self.rows)].format(text=text)
            for index, text in enumerate(paragraphs)
        ))


LAYOUTS = {
    "train": (
        Layout("report-card", '<article style="max-width:640px;margin:auto;border:1px solid #dce4ee">{rows}</article>',
               ('<header style="padding:18px;background:#eff5fc">{text}</header>',
                '<section style="padding:14px 18px;line-height:1.55">{text}</section>')),
        Layout("centered-letter", '<center><table role="presentation" width="600" cellpadding="0" cellspacing="0"><tbody>{rows}</tbody></table></center>',
               ('<tr><td style="padding:22px 28px;font-family:Georgia">{text}</td></tr>',
                '<tr><td style="padding:8px 28px 18px;border-top:1px solid #eee">{text}</td></tr>')),
        Layout("wide-brief", '<main style="padding:26px;background:#f3f5f8"><div style="max-width:720px;margin:0 auto">{rows}</div></main>',
               ('<div style="padding:16px 20px;background:#fff;border-radius:10px">{text}</div>',)),
        Layout("plain-note", '<div style="max-width:46em;font:16px/1.6 system-ui">{rows}</div>',
               ('<div style="margin-block:0 12px;overflow-wrap:anywhere">{text}</div>',)),
        Layout("thread-excerpt", '<blockquote style="margin:0;padding-inline-start:16px;border-inline-start:3px solid #768599">{rows}</blockquote>',
               ('<div style="padding-block:6px">{text}</div>',
                '<div style="color:#39434c;padding-block:7px">{text}</div>')),
        Layout("mail-columns", '<table role="presentation" width="100%" cellspacing="0"><tbody>{rows}</tbody></table>',
               ('<tr><td width="16">&nbsp;</td><td style="padding:8px;font-family:Arial">{text}</td></tr>',
                '<tr><td></td><td style="padding:8px 8px 14px">{text}</td></tr>')),
        Layout("brief-stack", '<section style="display:flex;flex-direction:column;gap:10px;max-width:42rem">{rows}</section>',
               ('<div style="border-bottom:1px solid #d8dee8;padding-bottom:10px">{text}</div>',)),
        Layout("single-column-digest", '<article style="background:#fffdf5;padding:24px;color:#26313d">{rows}</article>',
               ('<div style="font:18px/1.45 Georgia,serif;margin-bottom:12px">{text}</div>',
                '<div style="font:15px/1.55 Arial,sans-serif;margin-bottom:12px">{text}</div>')),
    ),
    "validation": (
        Layout("ruled-memo", '<div style="width:min(100%,620px);border-block:2px solid #b3bed1">{rows}</div>',
               ('<div style="margin:12px 20px;border-bottom:1px dotted #acb8c5">{text}</div>',)),
        Layout("edition", '<table role="presentation" align="center" border="0" cellpadding="0"><tbody>{rows}</tbody></table>',
               ('<tr><td bgcolor="#e8edf7" style="padding:10px 22px">{text}</td></tr>',
                '<tr><td valign="top" style="padding:11px 22px;width:520px">{text}</td></tr>')),
        Layout("panel-grid", '<section style="display:grid;grid-template-columns:minmax(0,1fr);row-gap:1rem">{rows}</section>',
               ('<div style="padding:12px 16px;box-shadow:0 1px 4px #b0b8c5">{text}</div>',)),
        Layout("mail-surface", '<div role="region" style="padding:12px;border-radius:6px;background:#f4f7f4">{rows}</div>',
               ('<div style="background:white;margin:5px 0;padding:7px 14px;word-break:break-word">{text}</div>',)),
    ),
    "test": (
        Layout("framed-message", '<article style="margin:0 auto;max-width:38rem;outline:1px solid #d8d8db">{rows}</article>',
               ('<div style="border-left:6px solid #173a5e;padding:10px 16px">{text}</div>',
                '<div style="padding:12px 22px;background:#f8f8fa">{text}</div>')),
        Layout("readable-letter", '<table role="presentation" width="580" border="0" style="border-collapse:separate;border-spacing:0 8px"><tbody>{rows}</tbody></table>',
               ('<tr><td style="font:15px/1.6 Verdana,sans-serif;padding:6px 18px">{text}</td></tr>',)),
        Layout("compact-sections", '<main style="margin-inline:auto;max-width:70ch;padding-inline:1.25rem">{rows}</main>',
               ('<section style="margin-block-end:0.75rem;padding-inline-start:1rem">{text}</section>',
                '<aside style="background:#f0f2f4;padding:0.75rem 1rem">{text}</aside>')),
        Layout("accessible-notice", '<div role="article" style="color:#172a37;background:#f6fbff;padding:18px">{rows}</div>',
               ('<div style="border-top:solid 1px #bdcada;padding:9px 0;line-height:1.7">{text}</div>',)),
    ),
}
