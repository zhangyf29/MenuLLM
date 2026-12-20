"""
MenuLLM — DeepSeek API 密钥安全录入窗口（写入项目根目录 .env，绝不打印密钥明文）
"""

from __future__ import annotations

import pathlib
import tkinter as tk
from tkinter import messagebox


PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
ENV_PATH = PROJECT_ROOT / ".env"


def _upsert_env_keys(updates: dict[str, str]) -> None:
    lines = ENV_PATH.read_text(encoding="utf-8").splitlines() if ENV_PATH.exists() else []
    seen: set[str] = set()
    new_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            k = stripped.split("=", 1)[0].strip()
            if k in updates:
                new_lines.append(f"{k}={updates[k]}")
                seen.add(k)
                continue
        new_lines.append(line)
    for k, v in updates.items():
        if k not in seen:
            new_lines.append(f"{k}={v}")
    ENV_PATH.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def main() -> None:
    root = tk.Tk()
    root.title("MenuLLM — 录入 DeepSeek API Key")
    root.geometry("520x250")
    root.resizable(False, False)
    root.attributes("-topmost", True)

    pad = {"padx": 16, "pady": 6}
    tk.Label(
        root,
        text="密钥将仅写入本项目 .env（已加入 .gitignore，不上传 GitHub，不在终端打印）。",
        fg="#374151",
        wraplength=480,
        justify="left",
    ).pack(anchor="w", padx=16, pady=(14, 6))

    tk.Label(root, text="DEEPSEEK_API_KEY（sk-...）：", anchor="w").pack(fill="x", padx=16, pady=(4, 0))
    key_var = tk.StringVar()
    key_entry = tk.Entry(root, textvariable=key_var, show="*", width=62)
    key_entry.pack(fill="x", **pad)
    key_entry.focus_set()

    show_var = tk.BooleanVar(value=False)

    def _toggle_show() -> None:
        key_entry.config(show="" if show_var.get() else "*")

    tk.Checkbutton(root, text="显示密钥明文", variable=show_var, command=_toggle_show).pack(anchor="w", padx=16)

    tk.Label(root, text="DEEPSEEK_BASE_URL（官方直连保持默认即可，中转站可修改）：", anchor="w").pack(
        fill="x", padx=16, pady=(6, 0)
    )
    url_var = tk.StringVar(value="https://api.deepseek.com")
    tk.Entry(root, textvariable=url_var, width=62).pack(fill="x", **pad)

    def _save() -> None:
        key = key_var.get().strip()
        url = url_var.get().strip() or "https://api.deepseek.com"
        if not key or len(key) < 10:
            messagebox.showwarning("格式提醒", "请输入有效的 DeepSeek API Key。")
            return
        _upsert_env_keys({"DEEPSEEK_API_KEY": key, "DEEPSEEK_BASE_URL": url})
        messagebox.showinfo("保存成功", "已安全写入 .env！\n请回到对话窗口回复“填好了”继续运行。")
        root.destroy()

    btn_frame = tk.Frame(root)
    btn_frame.pack(pady=10)
    tk.Button(btn_frame, text="保存并关闭", command=_save, width=16, bg="#1d4ed8", fg="white").pack(side="left", padx=8)
    tk.Button(btn_frame, text="取消", command=root.destroy, width=10).pack(side="left", padx=8)

    root.bind("<Return>", lambda _e: _save())
    root.mainloop()


if __name__ == "__main__":
    main()
