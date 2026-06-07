
"""
配置文件管理
"""
import os
from pathlib import Path
from typing import Any, Dict, Optional
import yaml


class Config:
    """配置管理类"""
    
    def __init__(self, config_path: Optional[str] = None):
        self._config: Dict[str, Any] = {}
        self._root = Path(__file__).parent.parent
        
        if config_path is None:
            config_path = self._root / "config" / "default.yaml"
        
        self.load(config_path)
    
    def load(self, config_path: str) -> None:
        """加载配置文件"""
        config_file = Path(config_path)
        if not config_file.exists():
            raise FileNotFoundError(f"配置文件不存在: {config_path}")
        
        with open(config_file, 'r', encoding='utf-8') as f:
            self._config = yaml.safe_load(f)
        
        # 替换路径中的 ${PROJECT_ROOT}
        self._resolve_paths()
    
    def _resolve_paths(self) -> None:
        """解析配置中的路径"""
        if 'paths' in self._config:
            root = str(self._root)
            paths = self._config['paths']
            
            for key, value in paths.items():
                if isinstance(value, str) and '${PROJECT_ROOT}' in value:
                    paths[key] = value.replace('${PROJECT_ROOT}', root)
                elif isinstance(value, dict):
                    for sub_key, sub_value in value.items():
                        if isinstance(sub_value, str) and '${PROJECT_ROOT}' in sub_value:
                            value[sub_key] = sub_value.replace('${PROJECT_ROOT}', root)
    
    def get(self, key: str, default: Any = None) -> Any:
        """获取配置值"""
        keys = key.split('.')
        value = self._config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    def set(self, key: str, value: Any) -> None:
        """设置配置值"""
        keys = key.split('.')
        config = self._config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
    
    @property
    def project_root(self) -> Path:
        return self._root
    
    @property
    def all(self) -> Dict[str, Any]:
        return self._config.copy()


# 全局配置实例
_config_instance: Optional[Config] = None


def get_config(config_path: Optional[str] = None) -> Config:
    """获取全局配置实例"""
    global _config_instance
    if _config_instance is None:
        _config_instance = Config(config_path)
    return _config_instance
