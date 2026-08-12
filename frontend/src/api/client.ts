import axios,{AxiosError,InternalAxiosRequestConfig} from "axios"; import {useAuthStore} from "../stores/authStore";
export const API_BASE_URL=import.meta.env.VITE_API_BASE_URL??"http://127.0.0.1:8000";
export const api=axios.create({baseURL:API_BASE_URL,timeout:180000,headers:{"Content-Type":"application/json"}});
let refreshPromise:Promise<string|null>|null=null;
api.interceptors.request.use((config:InternalAxiosRequestConfig)=>{const token=useAuthStore.getState().accessToken;if(token)config.headers.Authorization=`Bearer ${token}`;return config;});
api.interceptors.response.use(r=>r,async(error:AxiosError)=>{const original=error.config as (InternalAxiosRequestConfig&{_retry?:boolean})|undefined;if(!original||error.response?.status!==401||original._retry)return Promise.reject(error);original._retry=true;if(!refreshPromise)refreshPromise=useAuthStore.getState().refreshAccessToken().finally(()=>{refreshPromise=null});const token=await refreshPromise;if(!token){useAuthStore.getState().logoutLocal();return Promise.reject(error)}original.headers.Authorization=`Bearer ${token}`;return api(original)});
export function errorMessage(error:unknown){if(axios.isAxiosError(error)){const d=(error.response?.data as {detail?:string}|undefined)?.detail;return d??error.message}return error instanceof Error?error.message:"Unexpected error"}
export function rec(v:unknown):Record<string,unknown>{return v&&typeof v==='object'&&!Array.isArray(v)?v as Record<string,unknown>:{}}
export function arrayOf<T>(v:unknown,...keys:string[]):T[]{const o=rec(v);for(const key of keys){const x=o[key];if(Array.isArray(x))return x as T[]}return Array.isArray(v)?v as T[]:[]}

export function numberOf(
  value: unknown,
  fallback = 0,
): number {
  if (typeof value === "number") {
    return Number.isFinite(value)
      ? value
      : fallback;
  }

  if (
    typeof value === "string" &&
    value.trim() !== ""
  ) {
    const parsed = Number(value);

    if (Number.isFinite(parsed)) {
      return parsed;
    }
  }

  return fallback;
}

export function stringOf(
  value: unknown,
  fallback = "—",
): string {
  if (
    value === undefined ||
    value === null ||
    value === ""
  ) {
    return fallback;
  }

  return String(value);
}

export function boolOf(
  value: unknown,
): boolean {
  if (typeof value === "boolean") {
    return value;
  }

  if (typeof value === "number") {
    return value !== 0;
  }

  if (typeof value === "string") {
    const normalized = value
      .trim()
      .toLowerCase();

    return (
      normalized === "true" ||
      normalized === "1" ||
      normalized === "yes"
    );
  }

  return false;
}

export function percentage(
  value: unknown,
): string {
  const numeric = numberOf(
    value,
    Number.NaN,
  );

  if (
    !Number.isFinite(numeric) ||
    numeric <= 0
  ) {
    return "—";
  }

  const percent = numeric <= 1
    ? numeric * 100
    : numeric;

  return `${percent.toFixed(1)}%`;
}
