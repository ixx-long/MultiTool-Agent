# ─── 构建阶段 ─────────────────────────────────────────
FROM python:3.10-slim AS builder

WORKDIR /app

# 安装构建依赖
COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# ─── 运行阶段 ─────────────────────────────────────────
FROM python:3.10-slim AS runner

WORKDIR /app

# 从构建阶段复制已安装的包
COPY --from=builder /root/.local /root/.local

# 复制应用代码
COPY app/ ./app/
COPY examples/ ./examples/
COPY .env.example ./

# 确保 PATH 包含用户安装的包
ENV PATH=/root/.local/bin:$PATH
ENV PYTHONUNBUFFERED=1

# 暴露端口
EXPOSE 8000

# 启动命令
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
